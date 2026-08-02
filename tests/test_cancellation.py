# Copyright (C) 2016-present the asyncpg authors and contributors
# <see AUTHORS file>
#
# This module is part of asyncpg and is released under
# the Apache 2.0 License: http://www.apache.org/licenses/LICENSE-2.0


import asyncio
import ssl as ssl_module
import unittest
import unittest.mock

import asyncpg

from asyncpg import _testbase as tb
from asyncpg import connect_utils


class TestCancellation(tb.ConnectedTestCase):

    async def test_cancellation_01(self):
        st1000 = await self.con.prepare('SELECT 1000')

        async def test0():
            val = await self.con.execute('SELECT 42')
            self.assertEqual(val, 'SELECT 1')

        async def test1():
            val = await self.con.fetchval('SELECT 42')
            self.assertEqual(val, 42)

        async def test2():
            val = await self.con.fetchrow('SELECT 42')
            self.assertEqual(val, (42,))

        async def test3():
            val = await self.con.fetch('SELECT 42')
            self.assertEqual(val, [(42,)])

        async def test4():
            val = await self.con.prepare('SELECT 42')
            self.assertEqual(await val.fetchval(), 42)

        async def test5():
            self.assertEqual(await st1000.fetchval(), 1000)

        async def test6():
            self.assertEqual(await st1000.fetchrow(), (1000,))

        async def test7():
            self.assertEqual(await st1000.fetch(), [(1000,)])

        async def test8():
            cur = await st1000.cursor()
            self.assertEqual(await cur.fetchrow(), (1000,))

        for test in {test0, test1, test2, test3, test4, test5,
                     test6, test7, test8}:

            with self.subTest(testfunc=test), self.assertRunUnder(1):
                st = await self.con.prepare('SELECT pg_sleep(20)')
                task = self.loop.create_task(st.fetch())
                await asyncio.sleep(0.05)
                task.cancel()

                with self.assertRaises(asyncio.CancelledError):
                    await task

                async with self.con.transaction():
                    await test()

    async def test_cancellation_02(self):
        st = await self.con.prepare('SELECT 1')
        task = self.loop.create_task(st.fetch())
        await asyncio.sleep(0.05)
        task.cancel()
        self.assertEqual(await task, [(1,)])

    async def test_cancellation_03(self):
        with self.assertRaises(asyncpg.InFailedSQLTransactionError):
            async with self.con.transaction():
                task = self.loop.create_task(
                    self.con.fetch('SELECT pg_sleep(20)'))
                await asyncio.sleep(0.05)
                task.cancel()

                with self.assertRaises(asyncio.CancelledError):
                    await task

                await self.con.fetch('SELECT generate_series(0, 100)')

        self.assertEqual(
            await self.con.fetchval('SELECT 42'),
            42)

    async def test_cancellation_04(self):
        await self.con.fetchval('SELECT pg_sleep(0)')
        waiter = asyncio.Future()
        self.con._cancel_current_command(waiter)
        await waiter
        self.assertEqual(await self.con.fetchval('SELECT 42'), 42)


class TestCancelTransportSelection(unittest.IsolatedAsyncioTestCase):
    """Regression tests for issue #1211.

    Cancelling an in-flight query opens a separate, short-lived connection
    to deliver the CancelRequest.  That connection must honour the SSL
    negotiation mode selected for the main connection.  In particular, a
    ``direct``-TLS connection must NOT go through the Postgres STARTTLS
    (SSLRequest) negotiation -- doing so makes the server drop the socket,
    raising a misleading "connection lost" error and leaking the
    cancelled connection.

    These tests pin the transport-selection logic in ``_cancel`` without
    requiring a live direct-TLS-capable server: the transport factories
    are mocked and we assert which one the cancel path chose.
    """

    def _make_params(self, *, ssl, sslmode, ssl_negotiation):
        return connect_utils._ConnectionParameters(
            user='u', password=None, database='db', ssl=ssl,
            sslmode=sslmode, ssl_negotiation=ssl_negotiation,
            server_settings=None, target_session_attrs='any',
            krbsrvname=None, gsslib=None,
        )

    async def _run_cancel(self, *, addr, params):
        """Invoke connect_utils._cancel with all transport factories mocked.

        Returns a dict describing which factory was used so the test can
        assert the correct transport was selected.
        """
        loop = asyncio.get_running_loop()
        chosen = {}

        def _fake_transport(is_ssl):
            tr = unittest.mock.Mock()
            tr.get_extra_info.return_value = unittest.mock.Mock(
                family=None)
            return tr

        async def fake_create_connection(proto_factory, *args, **kwargs):
            chosen['path'] = 'direct_tls' if 'ssl' in kwargs else 'plain'
            chosen['ssl'] = kwargs.get('ssl')
            pr = proto_factory()
            pr.on_disconnect.set_result(True)
            return _fake_transport(chosen['path'] == 'direct_tls'), pr

        async def fake_create_unix_connection(proto_factory, path):
            chosen['path'] = 'unix'
            pr = proto_factory()
            pr.on_disconnect.set_result(True)
            return _fake_transport(False), pr

        async def fake_create_ssl_connection(proto_factory, *args, **kwargs):
            # This is the STARTTLS negotiation path -- it must NOT be used
            # for direct-TLS connections.
            chosen['path'] = 'starttls'
            pr = proto_factory()
            pr.on_disconnect.set_result(True)
            return _fake_transport(True), pr

        with unittest.mock.patch.object(
            loop, 'create_connection',
            side_effect=fake_create_connection,
        ), unittest.mock.patch.object(
            loop, 'create_unix_connection',
            side_effect=fake_create_unix_connection,
        ), unittest.mock.patch.object(
            connect_utils, '_create_ssl_connection',
            side_effect=fake_create_ssl_connection,
        ), unittest.mock.patch.object(
            connect_utils, '_set_nodelay', lambda sock: None,
        ), unittest.mock.patch.object(
            connect_utils, '_get_socket', lambda tr: unittest.mock.Mock(),
        ):
            await connect_utils._cancel(
                loop=loop, addr=addr, params=params,
                backend_pid=1, backend_secret=2)

        return chosen

    async def test_cancel_direct_tls_skips_starttls(self):
        # The heart of issue #1211: a direct-TLS connection must have its
        # cancel request sent over a direct-TLS transport, never STARTTLS.
        ctx = ssl_module.SSLContext(ssl_module.PROTOCOL_TLS_CLIENT)
        params = self._make_params(
            ssl=ctx,
            sslmode=connect_utils.SSLMode.verify_full,
            ssl_negotiation=connect_utils.SSLNegotiation.direct,
        )
        chosen = await self._run_cancel(addr=('127.0.0.1', 5432),
                                        params=params)
        self.assertEqual(chosen['path'], 'direct_tls')
        self.assertIs(chosen['ssl'], ctx)

    async def test_cancel_non_direct_tls_uses_starttls(self):
        # Parity: a non-direct (postgres negotiation) TLS connection still
        # uses the STARTTLS path for its cancel request.
        ctx = ssl_module.SSLContext(ssl_module.PROTOCOL_TLS_CLIENT)
        params = self._make_params(
            ssl=ctx,
            sslmode=connect_utils.SSLMode.verify_full,
            ssl_negotiation=connect_utils.SSLNegotiation.postgres,
        )
        chosen = await self._run_cancel(addr=('127.0.0.1', 5432),
                                        params=params)
        self.assertEqual(chosen['path'], 'starttls')

    async def test_cancel_plain_tcp(self):
        # Parity: a plain (non-SSL) TCP connection cancels over plain TCP.
        params = self._make_params(
            ssl=None,
            sslmode=connect_utils.SSLMode.disable,
            ssl_negotiation=connect_utils.SSLNegotiation.postgres,
        )
        chosen = await self._run_cancel(addr=('127.0.0.1', 5432),
                                        params=params)
        self.assertEqual(chosen['path'], 'plain')

    async def test_cancel_unix_socket(self):
        # Parity: a UNIX socket connection cancels over a UNIX socket.
        ctx = ssl_module.SSLContext(ssl_module.PROTOCOL_TLS_CLIENT)
        params = self._make_params(
            ssl=ctx,
            sslmode=connect_utils.SSLMode.verify_full,
            ssl_negotiation=connect_utils.SSLNegotiation.direct,
        )
        chosen = await self._run_cancel(addr='/tmp/.s.PGSQL.5432',
                                        params=params)
        self.assertEqual(chosen['path'], 'unix')

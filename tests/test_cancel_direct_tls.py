# Copyright (C) 2016-present the asyncpg authors and contributors
# <see AUTHORS file>
#
# This module is part of asyncpg and is released under
# the Apache 2.0 License: http://www.apache.org/licenses/LICENSE-2.0

"""Regression tests for the direct-TLS cancel path.

When a query is cancelled asyncpg opens a short-lived side connection
to deliver the ``CancelRequest``.  Prior to the fix in ``_cancel``
this side connection unconditionally performed the ``SSLRequest``
negotiation handshake even for parent connections that used
*direct* TLS (``ssl_negotiation='direct'``).  The server, expecting
raw TLS bytes on the wire, would drop the socket and asyncpg would
raise ``ConnectionError('unexpected connection lost')``.  The cancel
message was therefore never delivered and the backend query kept
running, leaking the server session.

The tests here exercise the branch-selection logic of
``connect_utils._cancel`` directly with a stub event loop.  This
approach lets us verify parity across all four transport modalities
- UNIX socket, plain TCP, negotiated (postgres) TLS, and direct TLS -
without requiring a live PostgreSQL 17+ cluster that supports
ALPN-based direct TLS negotiation.
"""

import asyncio
import ssl as ssl_module
import unittest
from unittest import mock

from asyncpg import _testbase as tb
from asyncpg import connect_utils
from asyncpg.connect_utils import (
    SSLMode,
    SSLNegotiation,
    _ConnectionParameters,
)


def _make_params(*, ssl=None, sslmode=SSLMode.disable,
                 ssl_negotiation=SSLNegotiation.postgres):
    return _ConnectionParameters(
        user='u',
        password=None,
        database='postgres',
        ssl=ssl,
        sslmode=sslmode,
        ssl_negotiation=ssl_negotiation,
        server_settings={},
        target_session_attrs='any',
        krbsrvname=None,
        gsslib=None,
    )


class _FakeTransport:
    def __init__(self):
        self.written = b''
        self.closed = False

    def write(self, data):
        self.written += data

    def close(self):
        self.closed = True

    def get_extra_info(self, name):
        # Return a stub socket for _set_nodelay's setsockopt call.
        if name == 'socket':
            sock = mock.MagicMock()
            sock.family = 0  # not AF_UNIX
            return sock
        return None


class _FakeLoop:
    """Enough of an asyncio loop for _cancel's connection setup.

    Records every ``create_*`` invocation so tests can assert exactly
    which transport factory the cancel path chose and with what
    kwargs (notably ``ssl=``).
    """

    def __init__(self):
        self.calls = []
        self._real_loop = asyncio.new_event_loop()

    def close(self):
        self._real_loop.close()

    def create_future(self):
        return self._real_loop.create_future()

    async def _make_pair(self, proto_factory):
        tr = _FakeTransport()
        pr = proto_factory()
        # Immediately resolve on_disconnect so _cancel returns promptly.
        pr.on_disconnect.set_result(True)
        return tr, pr

    async def create_connection(self, proto_factory, *addr, **kwargs):
        self.calls.append(('create_connection', addr, kwargs))
        return await self._make_pair(proto_factory)

    async def create_unix_connection(self, proto_factory, path, **kwargs):
        self.calls.append(('create_unix_connection', (path,), kwargs))
        return await self._make_pair(proto_factory)


def _run(loop, coro):
    return loop._real_loop.run_until_complete(coro)


class TestCancelPathBranchSelection(unittest.TestCase):
    """Unit tests for the transport selection inside ``_cancel``.

    These tests are the direct regression guard for the reported
    bug: the direct-TLS cancel path must NOT invoke the SSLRequest
    negotiation helper, and MUST attach the parent ssl context to a
    plain ``create_connection`` call so TLS is spoken immediately.
    """

    def setUp(self):
        self.loop = _FakeLoop()

    def tearDown(self):
        self.loop.close()

    def _call_cancel(self, *, addr, params):
        return _run(self.loop, connect_utils._cancel(
            loop=self.loop, addr=addr, params=params,
            backend_pid=1, backend_secret=2))

    def test_direct_tls_uses_direct_transport(self):
        # Parent connection was direct-TLS.  The cancel path must
        # open a plain create_connection with ssl=params.ssl and
        # must NOT touch _create_ssl_connection (which would perform
        # the SSLRequest handshake the server has already refused).
        ctx = ssl_module.SSLContext(ssl_module.PROTOCOL_TLS_CLIENT)
        params = _make_params(
            ssl=ctx,
            sslmode=SSLMode.require,
            ssl_negotiation=SSLNegotiation.direct,
        )

        with mock.patch.object(
                connect_utils, '_create_ssl_connection',
                side_effect=AssertionError(
                    '_create_ssl_connection must not be used '
                    'for direct-TLS cancel')) as m:
            self._call_cancel(addr=('127.0.0.1', 5432), params=params)

        m.assert_not_called()
        # Exactly one create_connection call, carrying ssl=ctx.
        self.assertEqual(len(self.loop.calls), 1)
        name, addr, kwargs = self.loop.calls[0]
        self.assertEqual(name, 'create_connection')
        self.assertEqual(addr, ('127.0.0.1', 5432))
        self.assertIs(kwargs.get('ssl'), ctx)

    def test_negotiated_tls_still_uses_starttls(self):
        # Parity check: negotiated ("postgres") SSL must keep going
        # through _create_ssl_connection so the STARTTLS handshake
        # is spoken.  This guards against a naive fix that would
        # break the non-direct SSL cancel path.
        ctx = ssl_module.SSLContext(ssl_module.PROTOCOL_TLS_CLIENT)
        params = _make_params(
            ssl=ctx,
            sslmode=SSLMode.require,
            ssl_negotiation=SSLNegotiation.postgres,
        )

        async def _fake_ssl_conn(proto_factory, *addr, **kwargs):
            tr = _FakeTransport()
            pr = proto_factory()
            pr.on_disconnect.set_result(True)
            return tr, pr

        with mock.patch.object(
                connect_utils, '_create_ssl_connection',
                side_effect=_fake_ssl_conn) as m:
            self._call_cancel(addr=('127.0.0.1', 5432), params=params)

        m.assert_called_once()
        # No plain create_connection with ssl= should have been used.
        for name, _, kwargs in self.loop.calls:
            self.assertNotIn('ssl', kwargs)

    def test_plain_tcp_uses_plain_transport(self):
        # Regression parity: non-SSL TCP must remain a plain socket
        # (no ssl kwarg, no STARTTLS).
        params = _make_params(ssl=None, sslmode=SSLMode.disable)

        self._call_cancel(addr=('127.0.0.1', 5432), params=params)

        self.assertEqual(len(self.loop.calls), 1)
        name, _, kwargs = self.loop.calls[0]
        self.assertEqual(name, 'create_connection')
        self.assertNotIn('ssl', kwargs)

    def test_unix_socket_uses_unix_transport(self):
        # Regression parity: UNIX socket cancels must use
        # create_unix_connection regardless of ssl params.
        ctx = ssl_module.SSLContext(ssl_module.PROTOCOL_TLS_CLIENT)
        params = _make_params(
            ssl=ctx,
            sslmode=SSLMode.require,
            ssl_negotiation=SSLNegotiation.direct,
        )

        self._call_cancel(addr='/tmp/.s.PGSQL.5432', params=params)

        self.assertEqual(len(self.loop.calls), 1)
        name, _, _ = self.loop.calls[0]
        self.assertEqual(name, 'create_unix_connection')

    def test_sslmode_allow_uses_plain_transport(self):
        # sslmode=allow means "try plain first, then upgrade on retry":
        # the cancel path already used a plain transport for this
        # case and the fix must preserve that behaviour.
        ctx = ssl_module.SSLContext(ssl_module.PROTOCOL_TLS_CLIENT)
        params = _make_params(
            ssl=ctx,
            sslmode=SSLMode.allow,
            ssl_negotiation=SSLNegotiation.postgres,
        )

        with mock.patch.object(
                connect_utils, '_create_ssl_connection') as m:
            self._call_cancel(addr=('127.0.0.1', 5432), params=params)

        m.assert_not_called()
        self.assertEqual(len(self.loop.calls), 1)
        name, _, kwargs = self.loop.calls[0]
        self.assertEqual(name, 'create_connection')
        self.assertNotIn('ssl', kwargs)


class TestCancelNoLeak(tb.ConnectedTestCase):
    """End-to-end sanity: cancelling an in-flight query on whatever
    transport this test cluster is configured with (plain TCP or
    UNIX, since the default cluster is not direct-TLS) must not
    leak a backend session.

    This is the "server-side count before and after" gradient check
    from the proposal, applied to the transports available in CI.
    A separate direct-TLS integration test is elided because the
    upstream test cluster does not (yet) run with direct-TLS enabled;
    the unit tests above cover the bug's branch directly.
    """

    async def _active_backends(self):
        return await self.con.fetchval(
            "SELECT count(*) FROM pg_stat_activity "
            "WHERE datname = current_database() "
            "AND pid <> pg_backend_pid() "
            "AND state = 'active'"
        )

    async def test_cancel_does_not_leak_backend(self):
        # Baseline: no other active queries besides ours.
        before = await self._active_backends()

        st = await self.con.prepare('SELECT pg_sleep(20)')
        task = self.loop.create_task(st.fetch())
        await asyncio.sleep(0.05)
        task.cancel()

        with self.assertRaises(asyncio.CancelledError):
            await task

        # Give the server a moment to reap the cancelled backend.
        for _ in range(50):
            after = await self._active_backends()
            if after <= before:
                break
            await asyncio.sleep(0.05)

        self.assertLessEqual(
            after, before,
            'cancel leaked an active backend session '
            '(before={}, after={})'.format(before, after))

        # And the connection must still be usable.
        self.assertEqual(await self.con.fetchval('SELECT 42'), 42)


if __name__ == '__main__':
    unittest.main()

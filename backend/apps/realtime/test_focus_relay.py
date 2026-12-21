import json
from datetime import timedelta
from unittest.mock import AsyncMock, patch

from channels.testing import WebsocketCommunicator
from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.cache import cache
from django.test import Client, TransactionTestCase, override_settings
from django.utils import timezone

from apps.realtime.consumers import DaemonConsumer
from apps.realtime.focus_relay import focus_group
from apps.realtime.models import DaemonConnection
from backend.asgi import application


RELAY_TOKEN = 'focus-relay-test-token'


def run(revision, run_id='focus-run', state='Sweeping'):
    return {
        'run_id': run_id,
        'revision': revision,
        'state': state,
        'samples_count': revision,
    }


def snapshot(status, history=None):
    return {'type': 'FOCUS_SNAPSHOT', 'status': status, 'history': history or []}


def sample(status):
    return {
        'type': 'FOCUS_SAMPLE_CAPTURED',
        'run_id': status['run_id'],
        'run': status,
        'position': 500,
        'hfr': 2.4,
        'star_count': 26,
    }


class FocusRelayTests(TransactionTestCase):
    def setUp(self):
        cache.clear()
        token = patch.dict('os.environ', {'ACHERNAR_RELAY_DEV_TOKEN': RELAY_TOKEN})
        token.start()
        self.addCleanup(token.stop)
        user_model = get_user_model()
        owner = user_model.objects.create_user(username='focus-owner')
        other = user_model.objects.create_user(username='another-observer')
        self.rig = DaemonConnection.objects.create(user=owner, hardware_id='focus-rig')
        self.second = DaemonConnection.objects.create(user=owner, hardware_id='second-rig')
        self.dev_rig = DaemonConnection.objects.create(hardware_id='dev-rig')
        self.owner_cookie = self.session_cookie(owner)
        self.other_cookie = self.session_cookie(other)

    @staticmethod
    def session_cookie(user):
        client = Client()
        client.force_login(user)
        session = client.cookies[settings.SESSION_COOKIE_NAME].value
        return f'{settings.SESSION_COOKIE_NAME}={session}'.encode()

    async def connect_gateway(self, rig):
        gateway = WebsocketCommunicator(application, f'/ws/gateway/{rig.id}/?token={RELAY_TOKEN}')
        self.assertTrue((await gateway.connect())[0])
        await gateway.send_json_to({'type': 'HELLO'})
        self.assertEqual((await gateway.receive_json_from())['type'], 'HELLO_ACK')
        return gateway

    def browser(self, rig, cookie=None, endpoint='focus'):
        headers = [(b'origin', b'http://testserver')]
        if cookie:
            headers.append((b'cookie', cookie))
        return WebsocketCommunicator(application, f'/ws/{endpoint}/{rig.id}/', headers=headers)

    async def test_owner_recovers_latest_run_and_other_rig_gets_only_its_own_updates(self):
        rig_gateway = await self.connect_gateway(self.rig)
        second_gateway = await self.connect_gateway(self.second)
        first = self.browser(self.rig, self.owner_cookie)
        second = self.browser(self.second, self.owner_cookie)
        legacy = self.browser(self.rig, endpoint='telemetry')
        self.assertTrue((await first.connect())[0])
        self.assertTrue((await second.connect())[0])
        self.assertTrue((await legacy.connect())[0])
        self.assertEqual((await legacy.receive_json_from())['type'], 'TELEMETRY_UPDATE')

        history = [run(1, 'last-run', 'Converged')]
        first_seed = snapshot(run(2), history)
        second_seed = snapshot(run(1, 'second-rig-run'))
        await rig_gateway.send_json_to(first_seed)
        await second_gateway.send_json_to(second_seed)
        self.assertEqual(await first.receive_json_from(), first_seed)
        self.assertEqual(await second.receive_json_from(), second_seed)

        update = sample(run(3))
        await rig_gateway.send_json_to(update)
        self.assertEqual(await first.receive_json_from(), update)
        self.assertTrue(await second.receive_nothing())
        self.assertTrue(await legacy.receive_nothing())

        late = self.browser(self.rig, self.owner_cookie)
        self.assertTrue((await late.connect())[0])
        self.assertEqual(await late.receive_json_from(), snapshot(run(3), history))

        await second_gateway.send_json_to({'type': 'HEARTBEAT'})
        self.assertEqual(await second.receive_json_from(), {'type': 'FOCUS_HEARTBEAT'})
        self.assertTrue(await first.receive_nothing())

        for socket in [late, first, second, legacy, rig_gateway, second_gateway]:
            await socket.disconnect()

    async def test_optional_fit_position_interval_reaches_live_and_late_observers(self):
        gateway = await self.connect_gateway(self.rig)
        observer = self.browser(self.rig, self.owner_cookie)
        self.assertTrue((await observer.connect())[0])

        # A usable fit may not support an interval. Preserve absence as sent.
        fit = {'method': 'Parabola', 'optimal_position': 10022.125, 'predicted_hfr': 2.4}
        history = [{**run(1, 'previous', 'Converged'), 'fit': fit}]
        seed = snapshot({**run(2, state='Evaluating'), 'fit': fit}, history)
        await gateway.send_json_to(seed)
        self.assertEqual(await observer.receive_json_from(), seed)

        fitted = {
            **run(3, state='Evaluating'),
            'fit': {
                **fit,
                'position_interval': {'level': 0.95, 'lower': 10003.25, 'upper': 10036.75},
            },
        }
        update = {
            'type': 'FOCUS_RUN_STATE_CHANGED',
            'run_id': fitted['run_id'],
            'old_state': 'Evaluating',
            'new_state': 'Evaluating',
            'run': fitted,
        }
        await gateway.send_json_to(update)
        self.assertEqual(await observer.receive_json_from(), update)

        late = self.browser(self.rig, self.owner_cookie)
        self.assertTrue((await late.connect())[0])
        self.assertEqual(await late.receive_json_from(), snapshot(fitted, history))

        terminal = {**fitted, **run(4, state='Converged')}
        final = snapshot(terminal, [*history, terminal])
        await gateway.send_json_to(final)
        self.assertEqual(await observer.receive_json_from(), final)
        self.assertEqual(await late.receive_json_from(), final)

        for socket in [late, observer, gateway]:
            await socket.disconnect()

    @override_settings(DEBUG=True)
    async def test_anonymous_dev_subscription_cannot_read_owned_rig(self):
        private_gateway = await self.connect_gateway(self.rig)
        dev_gateway = await self.connect_gateway(self.dev_rig)
        for cookie in [None, self.other_cookie]:
            denied = self.browser(self.rig, cookie)
            self.assertEqual(await denied.connect(), (False, 4404))

        dev = self.browser(self.dev_rig)
        self.assertTrue((await dev.connect())[0])
        idle = snapshot(run(0, '', 'Idle'))
        await dev_gateway.send_json_to(idle)
        self.assertEqual(await dev.receive_json_from(), idle)

        for socket in [dev, private_gateway, dev_gateway]:
            await socket.disconnect()

    @override_settings(DEBUG=False)
    async def test_ownerless_read_requires_dev_mode(self):
        gateway = await self.connect_gateway(self.dev_rig)
        for cookie in [None, self.owner_cookie]:
            browser = self.browser(self.dev_rig, cookie)
            self.assertEqual(await browser.connect(), (False, 4404))
        await gateway.disconnect()

    async def test_focus_socket_does_not_accept_commands(self):
        gateway = await self.connect_gateway(self.rig)
        observer = self.browser(self.rig, self.owner_cookie)
        self.assertTrue((await observer.connect())[0])
        await observer.send_json_to({'type': 'COMMAND', 'action': 'focus.abort', 'payload': {}})
        self.assertEqual(await observer.receive_output(), {'type': 'websocket.close', 'code': 4403})
        self.assertTrue(await gateway.receive_nothing())
        await observer.disconnect()
        await gateway.disconnect()

    async def test_replaced_gateway_resets_clients_and_cannot_replay_old_run(self):
        old = await self.connect_gateway(self.rig)
        observer = self.browser(self.rig, self.owner_cookie)
        self.assertTrue((await observer.connect())[0])
        previous = snapshot(run(14, 'old-run'))
        await old.send_json_to(previous)
        self.assertEqual(await observer.receive_json_from(), previous)

        replacement = await self.connect_gateway(self.rig)
        self.assertEqual(await observer.receive_output(), {'type': 'websocket.close', 'code': 1012})
        await observer.disconnect()
        fresh = self.browser(self.rig, self.owner_cookie)
        self.assertTrue((await fresh.connect())[0])
        self.assertTrue(await fresh.receive_nothing(), 'Old cached focus is cleared on gateway replacement')
        current = snapshot(run(0, '', 'Idle'))
        await replacement.send_json_to(current)
        self.assertEqual(await fresh.receive_json_from(), current)
        await old.send_json_to(sample(run(15, 'old-run')))
        await old.disconnect()
        self.assertTrue(await fresh.receive_nothing())

        await replacement.disconnect()
        self.assertEqual(await fresh.receive_output(), {'type': 'websocket.close', 'code': 1012})
        await fresh.disconnect()

    async def test_old_revisions_and_malformed_events_do_not_replace_latest_focus(self):
        gateway = await self.connect_gateway(self.rig)
        observer = self.browser(self.rig, self.owner_cookie)
        self.assertTrue((await observer.connect())[0])
        seed = snapshot(run(9))
        await gateway.send_json_to(seed)
        self.assertEqual(await observer.receive_json_from(), seed)
        await gateway.send_json_to(sample(run(8)))
        await gateway.send_json_to({**sample(run(10)), 'run_id': 'wrong-run'})
        await gateway.send_json_to({'type': 'HEARTBEAT'})
        self.assertEqual(await observer.receive_json_from(), {'type': 'FOCUS_HEARTBEAT'})

        late = self.browser(self.rig, self.owner_cookie)
        self.assertTrue((await late.connect())[0])
        self.assertEqual(await late.receive_json_from(), seed)
        for socket in [late, observer, gateway]:
            await socket.disconnect()

    async def test_expired_gateway_has_no_new_focus_subscriptions(self):
        gateway = await self.connect_gateway(self.rig)
        first = self.browser(self.rig, self.owner_cookie)
        self.assertTrue((await first.connect())[0])
        cached = snapshot(run(9))
        await gateway.send_json_to(cached)
        self.assertEqual(await first.receive_json_from(), cached)
        await DaemonConnection.objects.filter(pk=self.rig.pk).aupdate(
            last_heartbeat=timezone.now() - timedelta(days=1),
        )
        observer = self.browser(self.rig, self.owner_cookie)
        self.assertEqual(await observer.connect(), (False, 4404))
        await first.disconnect()
        await gateway.disconnect()

    async def test_history_refresh_does_not_put_full_runs_on_channel_layer(self):
        gateway = DaemonConsumer()
        gateway.daemon_id = str(self.rig.id)
        gateway.channel_name = 'gateway.focus'
        gateway.channel_layer = AsyncMock()
        await gateway.mark_daemon_connected()
        finished = run(45, 'previous', 'Converged')
        await gateway.receive(json.dumps(snapshot(run(46), [finished])))
        gateway.channel_layer.group_send.assert_awaited_once_with(focus_group(self.rig.id), {
            'type': 'focus_broadcast',
            'gateway': gateway.channel_name,
            'data': None,
        })

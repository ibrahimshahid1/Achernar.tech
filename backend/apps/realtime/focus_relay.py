"""Read-only browser subscriptions to live focus runs for one registered rig."""
import json

from channels.db import database_sync_to_async
from channels.generic.websocket import AsyncWebsocketConsumer
from django.conf import settings
from django.core.cache import cache
from django.db import transaction

from .models import DaemonConnection
from .state import daemon_is_live


FOCUS_EVENT_TYPES = frozenset({
    'FOCUS_RUN_STARTED',
    'FOCUS_RUN_STATE_CHANGED',
    'FOCUS_SAMPLE_CAPTURED',
    'FOCUS_RUN_CONVERGED',
    'FOCUS_RUN_FAILED',
})


def focus_group(daemon_id):
    return f'daemon_{daemon_id}_focus'


def focus_cache_keys(daemon_id):
    return f'achernar:focus_status:{daemon_id}', f'achernar:focus_history:{daemon_id}'


def run_revision(run):
    if not isinstance(run, dict) or not isinstance(run.get('run_id'), str):
        return -1
    revision = run.get('revision')
    return revision if type(revision) is int and revision >= 0 else -1


@database_sync_to_async
def store_focus_message(daemon_id, gateway_channel, message):
    """Advance a rig's snapshot only from its registered, live gateway."""
    snapshot = message['type'] == 'FOCUS_SNAPSHOT'
    run = message.get('status' if snapshot else 'run')
    revision = run_revision(run)
    if revision < 0:
        return False
    if snapshot:
        history = message.get('history')
        if not isinstance(history, list) or any(run_revision(item) < 0 for item in history):
            return False
    elif not run['run_id'] or message.get('run_id') != run['run_id']:
        return False

    with transaction.atomic():
        # The gateway replacement and disconnect paths use the same row lock
        # to clear the snapshot. An old writer cannot put it back afterward.
        daemon = DaemonConnection.objects.select_for_update().filter(
            id=daemon_id, gateway_channel_name=gateway_channel, is_connected=True,
        ).first()
        if not daemon_is_live(daemon):
            return False

        status_key, history_key = focus_cache_keys(daemon_id)
        previous = cache.get(status_key)
        if previous and previous['gateway'] == gateway_channel and revision < run_revision(previous['run']):
            return False
        status = {'gateway': gateway_channel, 'run': run}
        if snapshot:
            cache.set_many({
                status_key: status,
                history_key: {'gateway': gateway_channel, 'runs': history},
            }, timeout=None)
        else:
            cache.set(status_key, status, timeout=None)
        return True


class FocusTelemetryConsumer(AsyncWebsocketConsumer):
    """A session-bound observer that never accepts browser commands."""

    async def connect(self):
        self.daemon_id = str(self.scope['url_route']['kwargs']['daemon_id'])
        self.gateway_channel, _ = await self.focus_state()
        if not self.gateway_channel:
            await self.close(code=4404)
            return
        self.revision = -1
        self.group_name = focus_group(self.daemon_id)
        await self.channel_layer.group_add(self.group_name, self.channel_name)
        await self.accept()

        current, snapshot = await self.focus_state(include_snapshot=True)
        if current != self.gateway_channel:
            await self.close(code=1012)
        elif snapshot:
            await self.send_focus(snapshot)

    async def disconnect(self, close_code):
        if hasattr(self, 'group_name'):
            await self.channel_layer.group_discard(self.group_name, self.channel_name)

    async def receive(self, text_data=None, bytes_data=None):
        await self.close(code=4403)

    async def focus_gateway_reset(self, event):
        current, _ = await self.focus_state()
        if current != self.gateway_channel:
            await self.close(code=1012)

    async def focus_broadcast(self, event):
        data = event['data']
        current, snapshot = await self.focus_state(include_snapshot=data is None)
        if current != self.gateway_channel:
            await self.close(code=1012)
        elif event['gateway'] == self.gateway_channel:
            message = data if data is not None else snapshot
            if message:
                await self.send_focus(message)

    async def send_focus(self, data):
        if data['type'] == 'FOCUS_HEARTBEAT':
            if self.revision < 0:
                return
        else:
            run = data['status' if data['type'] == 'FOCUS_SNAPSHOT' else 'run']
            revision = run_revision(run)
            if revision < self.revision:
                return
            self.revision = revision
        await self.send(text_data=json.dumps(data))

    @database_sync_to_async
    def focus_state(self, include_snapshot=False):
        daemon = DaemonConnection.objects.filter(id=self.daemon_id).first()
        if not daemon_is_live(daemon) or not daemon.gateway_channel_name:
            return None, None
        user = self.scope.get('user')
        if daemon.user_id is None:
            allowed = settings.DEBUG
        else:
            allowed = bool(user and user.is_authenticated and user.pk == daemon.user_id)
        if not allowed:
            return None, None
        gateway = daemon.gateway_channel_name
        if not include_snapshot:
            return gateway, None
        status_key, history_key = focus_cache_keys(self.daemon_id)
        cached = cache.get_many([status_key, history_key])
        status = cached.get(status_key)
        history = cached.get(history_key)
        if not status or not history or status['gateway'] != gateway or history['gateway'] != gateway:
            return gateway, None
        return gateway, {'type': 'FOCUS_SNAPSHOT', 'status': status['run'], 'history': history['runs']}

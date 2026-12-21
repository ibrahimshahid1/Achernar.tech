from unittest import mock

from rest_framework.test import APITestCase

from apps.equipment import views


class RelayRigSelectionTests(APITestCase):
    def test_selected_offline_daemon_never_falls_back_to_local_hardware(self):
        with mock.patch.object(views, 'daemon_command_registry') as registry, \
             mock.patch.object(views, 'get_daemon') as get, \
             mock.patch.object(views, 'post_daemon') as post, \
             mock.patch.object(views, 'fetch_daemon_status') as fetch_status:
            for daemon_id in ('00000000-0000-0000-0000-000000000001', 'invalid-id', ''):
                for path in ('command', 'camera/start-stream', 'camera/snapshot'):
                    response = self.client.post(f'/api/equipment/{path}/', {
                        'daemon_id': daemon_id, 'action': 'camera.start_stream',
                    }, format='json')
                    self.assertEqual(response.status_code, 503)
                    self.assertEqual(response.data['daemon_id'], daemon_id)
                for path in ('connected', 'daemon-status'):
                    response = self.client.get(f'/api/equipment/{path}/', {'daemon_id': daemon_id})
                    self.assertEqual(response.status_code, 503)
            for local_call in (registry, get, post, fetch_status):
                local_call.assert_not_called()

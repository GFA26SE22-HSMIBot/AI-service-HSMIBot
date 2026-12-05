"""Persistent MQTT connection and dedicated outbound worker for fire alarms."""

import json
import logging
import queue
import ssl
import threading
import time

from paho.mqtt import client as mqtt
from paho.mqtt.packettypes import PacketTypes
from paho.mqtt.properties import Properties

log = logging.getLogger(__name__)


class FireEmergencyPublisher:
    def __init__(self, settings):
        self._queue = queue.Queue(maxsize=32)
        self._stop = threading.Event()
        self._connected = threading.Event()
        self._topic = settings.live_fire_mqtt_topic_prefix.rstrip('/') + '/emergency/events'
        self._client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=settings.live_fire_mqtt_client_id,
            protocol=mqtt.MQTTv5,
        )
        context = ssl.create_default_context(cafile=settings.live_fire_mqtt_ca_file)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        self._client.tls_set_context(context)
        with open(settings.live_fire_mqtt_password_file, encoding='utf-8') as password_file:
            password = password_file.read().rstrip('\n')
        if not password or '\n' in password:
            raise ValueError('Invalid fire MQTT password file')
        self._client.username_pw_set(settings.live_fire_mqtt_username, password)
        self._client.reconnect_delay_set(min_delay=1, max_delay=5)
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect
        self._thread = threading.Thread(target=self._run, name='fire-emergency-mqtt', daemon=True)
        self._host = settings.live_fire_mqtt_host

    def _on_connect(self, _client, _userdata, _flags, reason, _properties):
        if not reason.is_failure:
            self._connected.set()

    def _on_disconnect(self, _client, _userdata, _flags, _reason, _properties):
        self._connected.clear()

    def start(self):
        self._client.connect_async(self._host, port=8883, keepalive=30)
        self._client.loop_start()
        self._thread.start()

    def publish(self, event):
        try:
            self._queue.put_nowait((event, time.monotonic() + 10))
            return True
        except queue.Full:
            log.error('Fire emergency MQTT queue full; event=%s', event.get('eventId'))
            return False

    def _run(self):
        while not self._stop.is_set():
            try:
                event, deadline = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            while not self._connected.is_set() and not self._stop.is_set() and time.monotonic() < deadline:
                self._connected.wait(timeout=min(0.2, max(0, deadline - time.monotonic())))
            if not self._connected.is_set() or time.monotonic() >= deadline:
                log.error('Fire emergency MQTT disconnected; event=%s', event.get('eventId'))
                continue
            props = Properties(PacketTypes.PUBLISH)
            props.MessageExpiryInterval = 10
            info = self._client.publish(
                self._topic, json.dumps(event, separators=(',', ':')),
                qos=1, retain=False, properties=props,
            )
            if info.rc != mqtt.MQTT_ERR_SUCCESS:
                log.error('Fire emergency MQTT publish failed rc=%s event=%s', info.rc, event.get('eventId'))

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self._client.disconnect()
        self._client.loop_stop()

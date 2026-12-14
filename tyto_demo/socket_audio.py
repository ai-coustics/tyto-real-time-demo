"""Browser transport for the hosted demo. Text is JSON, binary is mono PCM16."""

import json

from pipecat.frames.frames import InputAudioRawFrame, InterruptionFrame, OutputAudioRawFrame
from pipecat.serializers.base_serializer import FrameSerializer


class BrowserAudio(FrameSerializer):
    def __init__(self, on_message):
        super().__init__()
        self.on_message = on_message

    async def serialize(self, frame):
        if isinstance(frame, InterruptionFrame):
            return '{"type":"clear"}'
        if isinstance(frame, OutputAudioRawFrame):
            return frame.audio  # Pipecat output is 24 kHz mono.

    async def deserialize(self, data):
        if isinstance(data, bytes):
            if len(data) == 640:  # the microphone worklet sends 20 ms at 16 kHz
                return InputAudioRawFrame(audio=data, sample_rate=16000, num_channels=1)
        elif len(data) <= 4096:
            try:
                message = json.loads(data)
            except ValueError:
                return
            if isinstance(message, dict):
                await self.on_message(message)

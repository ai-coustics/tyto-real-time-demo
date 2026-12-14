// One 20 ms packet per message. Worklet blocks can straddle packet boundaries.
class Mic extends AudioWorkletProcessor {
  constructor() {
    super();
    this.packet = new Int16Array(320);
    this.used = 0;
  }

  process(inputs) {
    const samples = inputs[0][0];
    if (!samples) return true;
    for (let i = 0; i < samples.length; i++) {
      this.packet[this.used++] = Math.max(-32768, Math.min(32767, samples[i] * 32768));
      if (this.used === this.packet.length) {
        this.port.postMessage(this.packet.buffer, [this.packet.buffer]);
        this.packet = new Int16Array(320);
        this.used = 0;
      }
    }
    return true;
  }
}
registerProcessor('mic', Mic);

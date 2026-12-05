# TheListener

Firmware for an always-on desk microphone. The device does one thing: stream audio.
Transcription, wake-phrase commands and meeting notes happen in
[TheInterface](https://github.com/FazalAAli/TheInterface), which consumes one or more listeners.

## Hardware

- ESP32-WROOM-32 dev board
- INMP441 I2S microphone: WS → GPIO25, SCK → GPIO26, SD → GPIO33, L/R → GND
- BOOT button (GPIO0): tap toggles meeting mode, long press drops a bookmark

## Wire protocol

TCP to the server (default port 8081). Each frame is `[type u8][len u16 LE][payload]`:

| type | payload |
|---|---|
| 1 audio | 512 samples, 16 kHz mono int16 LE (32 ms) |
| 2 button | `1` short press, `2` long press |
| 3 info | ASCII status on connect: reset reason, RSSI, dropped frames, uptime |

The firmware keeps a 2 s backlog to ride out WiFi stalls. Watchdogs reconnect WiFi after 30 s
offline and reboot after 120 s offline or a 10 s mic stall.

## Build

```bash
cp firmware/include/secrets.h.example firmware/include/secrets.h   # WiFi + server host
nix develop                                                        # PlatformIO
cd firmware && pio run -t upload && pio device monitor
```

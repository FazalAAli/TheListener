// TheListener P0: stream INMP441 audio + boot button events to ingest server over TCP.
//
// Wire format, one frame at a time: [type u8][len u16 LE][payload]
//   type 1 = audio, payload = 16 kHz mono int16 LE PCM (512 samples = 32 ms)
//   type 2 = button, payload = 1 byte (1 = short press, 2 = long press)
//   type 3 = info, payload = ASCII status, sent on every connect (reset reason, rssi, drops)
//
// A mic task reads I2S into a 2 s message buffer so WiFi stalls don't drop audio; loop() drains it.
//
// Build env `usb` (-DUSB_STREAM) sends the same frames over USB serial instead of WiFi,
// for bench tests with server/serial_capture.py. Logging is off there (it would corrupt frames).
//
// INMP441 wiring: VDD->3V3, GND->GND, L/R->GND, WS->25, SCK->26, SD->33
#include <Arduino.h>
#include <WiFi.h>
#include <ESP_I2S.h>
#include <freertos/message_buffer.h>
#include <esp_task_wdt.h>

#ifdef USB_STREAM
  #define LINK Serial
  #define LOG(...)
#else
  #include "secrets.h"
  #define LINK client
  #define LOG(...) Serial.printf(__VA_ARGS__)
#endif

constexpr int PIN_WS = 25, PIN_SCK = 26, PIN_SD = 33, PIN_BTN = 0;
constexpr int RATE = 16000;
constexpr int SAMPLES = 512;            // 32 ms per frame
constexpr int GAIN_SHIFT = 14;          // 32->16 bit. Lower = louder. Tune by ear on the WAVs.
// ponytail: L/R->GND puts the mic in the left slot; if the WAVs are silent, flip to RIGHT.
constexpr int8_t SLOT = I2S_STD_SLOT_LEFT;
// ponytail: 64 frames = 2 s of backlog (~66 KB; largest free block ~110 KB). Longer outages drop
// audio; SD buffer is the upgrade. Each message costs its bytes + a 4-byte length header.
constexpr size_t BACKLOG_BYTES = 64 * (sizeof(int16_t) * SAMPLES + sizeof(size_t));
constexpr uint32_t LONG_PRESS_MS = 1000, DEBOUNCE_MS = 30, RECONNECT_MS = 2000;
constexpr uint8_t T_AUDIO = 1, T_BUTTON = 2, T_INFO = 3;
// Self-healing: the board sits unattended, so every stuck state ends in a reconnect or reboot.
// WDT > worst-case blocking write (10 x 1 s select retries in NetworkClient::write).
constexpr uint32_t WDT_MS = 30000, WIFI_KICK_MS = 30000, REBOOT_OFFLINE_MS = 120000, MIC_STALL_MS = 10000;

I2SClass i2s;
WiFiClient client;
MessageBufferHandle_t backlog;
volatile uint32_t dropped = 0;          // frames lost because the backlog was full
int16_t pcm[SAMPLES];                   // loop()'s copy of one frame

void micTask(void*) {
  static int32_t raw[SAMPLES];
  static int16_t out[SAMPLES];
  // INMP441 output thumps for ~0.5 s after power-up; drop it.
  for (int i = 0; i < RATE / 2 / SAMPLES + 1; i++) i2s.readBytes((char*)raw, sizeof(raw));
  while (true) {
    int n = i2s.readBytes((char*)raw, sizeof(raw)) / sizeof(int32_t);
    for (int i = 0; i < n; i++) {
      int32_t s = raw[i] >> GAIN_SHIFT;
      out[i] = s > 32767 ? 32767 : s < -32768 ? -32768 : s;
    }
    if (n && !xMessageBufferSend(backlog, out, n * sizeof(int16_t), 0)) dropped++;
  }
}

void setupI2S() {
  i2s.setPins(PIN_SCK, PIN_WS, -1, PIN_SD);
  if (!i2s.begin(I2S_MODE_STD, RATE, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO, SLOT)) {
    LOG("I2S init failed\n");
    while (true) delay(1000);
  }
}

bool sendFrame(uint8_t type, const void* data, uint16_t len) {
  uint8_t hdr[3] = {type, uint8_t(len), uint8_t(len >> 8)};
  return LINK.write(hdr, 3) == 3 && LINK.write((const uint8_t*)data, len) == len;
}

// ponytail: button presses while offline are dropped; audio survives up to BACKLOG_BYTES.
bool ensureConnected() {
#ifdef USB_STREAM
  return true;
#else
  static uint32_t lastTry = 0;
  if (client.connected()) return true;
  if (WiFi.status() != WL_CONNECTED || millis() - lastTry < RECONNECT_MS) return false;
  lastTry = millis();
  if (!client.connect(SERVER_HOST, SERVER_PORT, 1000)) return false;
  client.setNoDelay(true);
  char info[96];
  int len = snprintf(info, sizeof(info), "reset=%d rssi=%d dropped=%lu uptime_s=%lu",
                     (int)esp_reset_reason(), WiFi.RSSI(), (unsigned long)dropped, millis() / 1000);
  sendFrame(T_INFO, info, len);
  LOG("connected: %s\n", info);
  return true;
#endif
}

void pollButton() {
  static bool down = false;
  static uint32_t since = 0;
  bool pressed = digitalRead(PIN_BTN) == LOW;
  uint32_t now = millis();
  if (pressed == down || now - since < DEBOUNCE_MS) return;
  if (down) {  // released
    uint8_t kind = (now - since >= LONG_PRESS_MS) ? 2 : 1;
    LOG("button %s\n", kind == 2 ? "long" : "short");
    if (ensureConnected()) sendFrame(T_BUTTON, &kind, 1);
  }
  down = pressed;
  since = now;
}

void setup() {
  // Allocate before WiFi: afterwards the heap is too fragmented for one 66 KB block.
  backlog = xMessageBufferCreate(BACKLOG_BYTES);
  pinMode(PIN_BTN, INPUT_PULLUP);
#ifdef USB_STREAM
  Serial.begin(921600);  // 32 KB/s of audio needs > 320 kbaud
#else
  Serial.begin(115200);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);  // modem sleep adds latency and drops packets at this rate
  WiFi.begin(WIFI_SSID, WIFI_PASS);
#endif
  if (!backlog) {
    LOG("backlog alloc failed (%u bytes, largest free block %u)\n", (unsigned)BACKLOG_BYTES,
        (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));
    while (true) delay(1000);
  }
  setupI2S();
  // Core 1 next to loop(), higher priority: blocks on I2S DMA, so it only wakes every 32 ms.
  xTaskCreatePinnedToCore(micTask, "mic", 4096, nullptr, 5, nullptr, 1);
  esp_task_wdt_config_t wdt = {WDT_MS, 0, true};  // panic -> reboot if loop() hangs
  esp_task_wdt_reconfigure(&wdt);
  esp_task_wdt_add(nullptr);
}

void watchdogs(bool online, bool gotAudio) {
  static uint32_t lastOnline = millis(), lastAudio = millis(), lastKick = 0;
  uint32_t now = millis();
  esp_task_wdt_reset();
  if (gotAudio || !online) lastAudio = now;  // mic stall only matters while we can send
  if (online) lastOnline = now;
  if (now - lastAudio > MIC_STALL_MS) { LOG("mic stalled, rebooting\n"); ESP.restart(); }
#ifndef USB_STREAM
  if (now - lastOnline > REBOOT_OFFLINE_MS) { LOG("offline too long, rebooting\n"); ESP.restart(); }
  if (now - lastOnline > WIFI_KICK_MS && now - lastKick > WIFI_KICK_MS) {
    LOG("offline %lus, wifi status %d, kicking wifi\n", (now - lastOnline) / 1000, WiFi.status());
    lastKick = now;
    WiFi.disconnect();
    WiFi.begin(WIFI_SSID, WIFI_PASS);
  }
#endif
}

void loop() {
  pollButton();
  // Hold frames in the backlog while offline; they go out once reconnected.
  if (!ensureConnected()) { watchdogs(false, false); delay(10); return; }
  size_t got = xMessageBufferReceive(backlog, pcm, sizeof(pcm), pdMS_TO_TICKS(50));
  watchdogs(true, got > 0);
#ifdef USB_STREAM
  if (got) sendFrame(T_AUDIO, pcm, got);
#else
  if (got && !sendFrame(T_AUDIO, pcm, got)) {
    LOG("send failed, reconnecting\n");
    client.stop();
  }
#endif
}

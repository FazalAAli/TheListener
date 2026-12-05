// TheListener P0: stream INMP441 audio + boot button events to ingest server over TCP.
//
// Wire format, one frame at a time: [type u8][len u16 LE][payload]
//   type 1 = audio, payload = 16 kHz mono int16 LE PCM
//   type 2 = button, payload = 1 byte (1 = short press, 2 = long press)
//
// Build env `usb` (-DUSB_STREAM) sends the same frames over USB serial instead of WiFi,
// for bench tests with server/serial_capture.py. Logging is off there (it would corrupt frames).
//
// INMP441 wiring: VDD->3V3, GND->GND, L/R->GND, WS->25, SCK->26, SD->33
#include <Arduino.h>
#include <WiFi.h>
#include <ESP_I2S.h>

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
constexpr uint32_t LONG_PRESS_MS = 1000, DEBOUNCE_MS = 30, RECONNECT_MS = 2000;
constexpr uint8_t T_AUDIO = 1, T_BUTTON = 2;

I2SClass i2s;
WiFiClient client;
int32_t raw[SAMPLES];
int16_t pcm[SAMPLES];

void setupI2S() {
  i2s.setPins(PIN_SCK, PIN_WS, -1, PIN_SD);
  if (!i2s.begin(I2S_MODE_STD, RATE, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO, SLOT)) {
    LOG("I2S init failed\n");
    while (true) delay(1000);
  }
  // INMP441 output thumps for ~0.5 s after power-up; drop it.
  for (int i = 0; i < RATE / 2 / SAMPLES + 1; i++) i2s.readBytes((char*)raw, sizeof(raw));
}

bool sendFrame(uint8_t type, const void* data, uint16_t len) {
  uint8_t hdr[3] = {type, uint8_t(len), uint8_t(len >> 8)};
  return LINK.write(hdr, 3) == 3 && LINK.write((const uint8_t*)data, len) == len;
}

// ponytail: audio and button presses while offline are dropped; SD buffering comes later.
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
  LOG("connected to server\n");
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
  pinMode(PIN_BTN, INPUT_PULLUP);
#ifdef USB_STREAM
  Serial.begin(921600);  // 32 KB/s of audio needs > 320 kbaud
#else
  Serial.begin(115200);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);  // modem sleep adds latency and drops packets at this rate
  WiFi.begin(WIFI_SSID, WIFI_PASS);
#endif
  setupI2S();
}

void loop() {
  int n = i2s.readBytes((char*)raw, sizeof(raw)) / sizeof(int32_t);
  for (int i = 0; i < n; i++) {
    int32_t s = raw[i] >> GAIN_SHIFT;
    pcm[i] = s > 32767 ? 32767 : s < -32768 ? -32768 : s;
  }
  pollButton();
#ifdef USB_STREAM
  sendFrame(T_AUDIO, pcm, n * sizeof(int16_t));
#else
  if (ensureConnected() && !sendFrame(T_AUDIO, pcm, n * sizeof(int16_t))) client.stop();
#endif
}

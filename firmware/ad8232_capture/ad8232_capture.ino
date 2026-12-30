// AD8232 capture sketch for an ESP32-S3 (Arduino-ESP32 core). *** NOT COMPILED OR RUN ON A BOARD YET ***
// Written for the validation bench in docs/ad8232_bringup_plan.md; check pins against your board.
//
// Wiring (3.3 V logic; power the AD8232 module from the same 3V3):
//   AD8232 OUT -> GPIO1 (ADC1_CH0)   LO+ -> GPIO4   LO- -> GPIO5   3.3V -> 3V3   GND -> GND   SDN -> 3V3
// Output lines (one per sample, 460800 baud):  sample_index,adc_counts,lo_plus,lo_minus
// sample_index comes from a hardware timer tick, NOT from the loop count, so a late loop shows up as a gap
// in the counter instead of being hidden (spec R1/R6). Samples are raw: no filtering, no fill (R5).
#include "esp_timer.h"

static const uint32_t FS_HZ = 250;           // spec R2: >= 250 Hz
static const int PIN_OUT = 1, PIN_LOP = 4, PIN_LOM = 5;
static volatile uint32_t tick = 0;
static uint32_t last_tick = 0;

static void IRAM_ATTR on_timer(void*) { tick++; }

void setup() {
  Serial.begin(460800);
  pinMode(PIN_LOP, INPUT);
  pinMode(PIN_LOM, INPUT);
  analogReadResolution(12);
  analogSetPinAttenuation(PIN_OUT, ADC_11db);
  delay(500);
  Serial.println("#fw=ad8232_capture 0.1");
  Serial.printf("#fs=%u adc=esp32s3_internal_12bit atten=11dB\n", FS_HZ);
  esp_timer_handle_t h;
  const esp_timer_create_args_t a = {.callback = &on_timer, .arg = nullptr,
                                     .dispatch_method = ESP_TIMER_TASK, .name = "fs"};
  esp_timer_create(&a, &h);
  esp_timer_start_periodic(h, 1000000UL / FS_HZ);
}

void loop() {
  uint32_t t = tick;
  if (t == last_tick) return;
  last_tick = t;
  int v = analogRead(PIN_OUT);
  Serial.printf("%u,%d,%d,%d\n", t, v, digitalRead(PIN_LOP), digitalRead(PIN_LOM));
}

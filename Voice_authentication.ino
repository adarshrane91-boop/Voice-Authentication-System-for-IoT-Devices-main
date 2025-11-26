#include <WiFi.h>

const char* ssid = ".";       
const char* password = "12345678"; 

WiFiServer server(12345);  

void setup() {
  Serial.begin(115200);    
  pinMode(46, OUTPUT);      
  digitalWrite(46, LOW);     

  WiFi.begin(ssid, password);
  Serial.print("Connecting to WiFi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println();
  Serial.print("Connected! IP address: ");
  Serial.println(WiFi.localIP());

  server.begin();
  Serial.println("TCP server started, waiting for clients...");
}

void loop() {
  WiFiClient client = server.available();

  if (client) {
    Serial.println("Client connected");
    while (client.connected()) {
      if (client.available()) {
        String cmd = client.readStringUntil('\n');
        cmd.trim();  // Remove trailing whitespace and newlines

        Serial.print("Received command: ");
        Serial.println(cmd);

        if (cmd == "ON") {
          digitalWrite(46, HIGH);
          client.println("Light turned ON");
          Serial.println("Light turned ON");
        } else if (cmd == "OFF") {
          digitalWrite(46, LOW);
          client.println("Light turned OFF");
          Serial.println("Light turned OFF");
        } else {
          client.println("Unknown command");
          Serial.println("Unknown command");
        }
      }
    }
    client.stop();
    Serial.println("Client disconnected");
  }
}

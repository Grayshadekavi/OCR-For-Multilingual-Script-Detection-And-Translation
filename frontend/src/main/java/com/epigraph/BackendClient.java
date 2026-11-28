package com.epigraph;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;

/**
 * Robust Client for interfacing Java Frontend with Python Agentic Backend.
 * Features automatic HTTP REST connection with transparent process-level fallback.
 */
public class BackendClient {

    private static final String API_URL = "http://127.0.0.1:8000/api/pipeline/run";
    private final HttpClient httpClient;

    public BackendClient() {
        this.httpClient = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(3))
                .build();
    }

    public String runPipeline(String sourceLang, String text, String imageB64) throws Exception {
        // Construct JSON payload
        String jsonPayload = String.format(
                "{\"source_language\":\"%s\",\"input_text\":\"%s\",\"image_b64\":%s,\"target_language\":\"Sanskrit\"}",
                escapeJson(sourceLang),
                escapeJson(text),
                imageB64 != null ? "\"" + imageB64 + "\"" : "null"
        );

        try {
            // Attempt 1: REST API call to Python Backend Server
            HttpRequest request = HttpRequest.newBuilder()
                    .uri(URI.create(API_URL))
                    .header("Content-Type", "application/json")
                    .timeout(Duration.ofSeconds(15))
                    .POST(HttpRequest.BodyPublishers.ofString(jsonPayload, StandardCharsets.UTF_8))
                    .build();

            HttpResponse<String> response = httpClient.send(request, HttpResponse.BodyHandlers.ofString());
            if (response.statusCode() == 200) {
                return response.body();
            }
        } catch (Exception httpEx) {
            System.err.println("[BackendClient] HTTP server offline (" + httpEx.getMessage() + "). Initiating Self-Healing CLI fallback...");
        }

        // Attempt 2: Self-Healing Process Fallback: Invoke Python directly
        return executePythonDirectFallback(sourceLang, text);
    }

    private String executePythonDirectFallback(String sourceLang, String text) throws Exception {
        String scriptPath = "backend/app.py";
        ProcessBuilder pb = new ProcessBuilder(
                "python3", scriptPath,
                "--lang", sourceLang,
                "--text", text
        );
        pb.redirectErrorStream(true);
        Process process = pb.start();

        StringBuilder output = new StringBuilder();
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(process.getInputStream(), StandardCharsets.UTF_8))) {
            String line;
            while ((line = reader.readLine()) != null) {
                output.append(line).append("\n");
            }
        }
        process.waitFor();
        return output.toString();
    }

    private String escapeJson(String s) {
        if (s == null) return "";
        return s.replace("\\", "\\\\")
                .replace("\"", "\\\"")
                .replace("\b", "\\b")
                .replace("\f", "\\f")
                .replace("\n", "\\n")
                .replace("\r", "\\r")
                .replace("\t", "\\t");
    }
}

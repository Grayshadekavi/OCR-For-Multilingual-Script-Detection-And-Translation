package com.epigraph;

import javafx.beans.property.SimpleStringProperty;
import javafx.beans.property.StringProperty;

/**
 * Data Model for the Added Glyphs & Forensics Table in the Java UI.
 */
public class ImputationRecord {
    private final StringProperty damagedToken;
    private final StringProperty addedCharacter;
    private final StringProperty restoredToken;
    private final StringProperty confidence;
    private final StringProperty reason;

    public ImputationRecord(String damagedToken, String addedCharacter, String restoredToken, String confidence, String reason) {
        this.damagedToken = new SimpleStringProperty(damagedToken);
        this.addedCharacter = new SimpleStringProperty(addedCharacter);
        this.restoredToken = new SimpleStringProperty(restoredToken);
        this.confidence = new SimpleStringProperty(confidence);
        this.reason = new SimpleStringProperty(reason);
    }

    public StringProperty damagedTokenProperty() { return damagedToken; }
    public StringProperty addedCharacterProperty() { return addedCharacter; }
    public StringProperty restoredTokenProperty() { return restoredToken; }
    public StringProperty confidenceProperty() { return confidence; }
    public StringProperty reasonProperty() { return reason; }
}

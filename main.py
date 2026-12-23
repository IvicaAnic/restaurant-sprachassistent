from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from google import genai
import speech_recognition as sr
import json
import io
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

app = FastAPI()
client = genai.Client()

DB_FILE = "restaurant_daten.json"

def lade_daten():
    """Lädt Speisekarte, Infos, Reservierungen und Bestellungen oder erstellt Demo-Daten."""
    if not os.path.exists(DB_FILE):
        jetzt_zeit = datetime.now(ZoneInfo("Europe/Zagreb")).strftime("%H:%M")
        daten = {
            "restaurant_info": {
                "name": "Konoba Riva Dalmatia",
                "wlan": "KonobaRiva_Guest (Passwort: adria2026)",
                "oeffnungszeiten": "Täglich 11:30 bis 23:30 Uhr, warme Küche durchgehend",
                "zahlung": "Bar (Euro) und alle gängigen Kredit-/EC-Karten",
                "spezialitaeten": "Frischer Adriafisch vom Grill (Brancin, Orada), Peka (unter der Glocke – 2 Std. Vorbestellung), Schwarzes Risotto (Crni rižot), Cevapcici und hausgemachte Pasticada."
            },
            "speisekarte": [
                {"kategorie": "Fisch & Meer", "name": "Gegrillter Wolfsbarsch (Brancin) mit Mangold", "preis": "22 €", "allergene": "Fisch"},
                {"kategorie": "Fisch & Meer", "name": "Schwarzes Tintenfisch-Risotto (Crni rižot)", "preis": "16 €", "allergene": "Weichtiere, Laktose"},
                {"kategorie": "Dalmatinisch", "name": "Dalmatinische Peka (Kalb & Kartoffeln, ab 2 Pers.)", "preis": "44 €", "allergene": "Keine"},
                {"kategorie": "Grill & Fleisch", "name": "Ćevapčići mit Ajvar, Zwiebeln & Fladenbrot", "preis": "14 €", "allergene": "Gluten"},
                {"kategorie": "Getränke", "name": "Hauswein Plavac Mali (0,5l) & Mineralwasser", "preis": "12 €", "allergene": "Sulfite"}
            ],
            "bestellungen": [
                {
                    "id": 1,
                    "zeit": jetzt_zeit,
                    "typ": "Service",
                    "tisch": "12 (Terrasse)",
                    "abteilung": "Service",
                    "anliegen": "Bitte Rechnung mit Kartenzahlung bringen",
                    "status": "Offen"
                },
                {
                    "id": 2,
                    "zeit": jetzt_zeit,
                    "typ": "Reservierung",
                    "tisch": "4 Personen • Heute 20:00 Uhr",
                    "abteilung": "Reservierung",
                    "anliegen": "Tisch auf der Meerblick-Terrasse (Gast: Familie Weber)",
                    "status": "Offen"
                }
            ]
        }
        speichere_daten(daten)
    with open(DB_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def speichere_daten(daten):
    with open(DB_FILE, "w", encoding="utf-8") as f:
        json.dump(daten, f, ensure_ascii=False, indent=2)

# --- PYDANTIC MODELLE ---

class RestaurantAntwort(BaseModel):
    antwort_text: str            # Wird laut vorgelesen (ohne Sonderzeichen)
    ist_auftrag: bool            # True bei Bestellung, Kellner-Ruf, Rechnung oder Tischreservierung
    abteilung: str               # "Küche", "Service", "Reservierung" oder ""
    tisch_oder_zeit: str         # z.B. "Tisch 5" oder "Heute 20:00 (4 Pers.)"
    anliegen_kurz: str           # Kurze Zusammenfassung für das Personal-Tablet

class TextAnfrage(BaseModel):
    frage: str
    tisch: str = "5"
    sprache: str = "de-DE"

class DirektAuftrag(BaseModel):
    tisch: str
    abteilung: str
    anliegen: str

# --- GEMINI LOGIK ---

def verarbeite_gast_anfrage(user_text: str, tisch: str = "5", sprache: str = "de-DE") -> dict:
    daten = lade_daten()
    jetzt = datetime.now(ZoneInfo("Europe/Zagreb")).strftime("%d.%m.%Y, %H:%M")

    sprach_name = {
        "de-DE": "Deutsch",
        "en-US": "Englisch",
        "hr-HR": "Kroatisch"
    }.get(sprache, "Deutsch")

    prompt = f"""Du bist ein herzlicher, schneller KI-Kellner und Restaurant-Assistent in der 'Konoba Riva Dalmatia' an der kroatischen Adriaküste.
Aktuelle Uhrzeit: {jetzt} Uhr.
Aktueller Tisch des Gastes (falls am Tisch): {tisch if tisch else 'Unbekannt / Telefonisch'}.
Antwortsprache: Antworte IMMER auf {sprach_name} (außer der Gast spricht eindeutig eine andere Sprache, dann antworte in seiner Sprache).

Restaurant-Infos & Speisekarte:
{json.dumps(daten["restaurant_info"], ensure_ascii=False)}
{json.dumps(daten["speisekarte"], ensure_ascii=False)}

Aussage des Gastes: "{user_text}"

Deine Aufgaben:
1. Bei Fragen zur Speisekarte, Allergenen, WLAN, Zahlung oder Öffnungszeiten: Antworte freundlich, kurz und direkt (ist_auftrag = false).
2. Wenn der Gast etwas bestellen möchte (Essen/Getränke), nach der Rechnung fragt, Besteck/Servietten wünscht oder einen Tisch reservieren möchte:
   - Setze 'ist_auftrag' auf true.
   - Wähle die passende Abteilung: 'Küche' (für Speisen/Peka), 'Service' (für Getränke, Rechnung, Besteck), oder 'Reservierung' (für Tischreservierungen).
   - Trage in 'tisch_oder_zeit' die Tischnummer (z.B. 'Tisch {tisch}') oder die gewünschte Reservierungszeit + Personenzahl ein.
   - Formuliere in 'anliegen_kurz' eine knappe Arbeitsanweisung auf Deutsch/Kroatisch für das Personal.
   - Bestätige dem Gast in 'antwort_text' herzlich, dass der Wunsch sofort weitergeleitet wurde.
3. WICHTIG für 'antwort_text': Verwende KEINE Sternchen (*), Rauten (#) oder Aufzählungszeichen, damit die Sprachausgabe flüssig vorliest.
"""

    for versuch in range(2):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": RestaurantAntwort,
                },
            )
            ergebnis = json.loads(response.text)
            break
        except Exception as e:
            if "429" in str(e) and versuch == 0:
                time.sleep(5)
                continue
            return {
                "status": "error",
                "text": user_text,
                "answer": "Entschuldigung, es gibt gerade eine kurze Störung. Bitte versuchen Sie es gleich noch einmal.",
                "auftrag_gespeichert": False
            }

    auftrag_gespeichert = False
    if ergebnis.get("ist_auftrag") and ergebnis.get("anliegen_kurz"):
        neue_id = max([a["id"] for a in daten["bestellungen"]], default=0) + 1
        neuer_eintrag = {
            "id": neue_id,
            "zeit": datetime.now(ZoneInfo("Europe/Zagreb")).strftime("%H:%M"),
            "typ": ergebnis.get("abteilung") or "Service",
            "tisch": ergebnis.get("tisch_oder_zeit") or f"Tisch {tisch}",
            "abteilung": ergebnis.get("abteilung") or "Service",
            "anliegen": ergebnis["anliegen_kurz"],
            "status": "Offen"
        }
        daten["bestellungen"].append(neuer_eintrag)
        speichere_daten(daten)
        auftrag_gespeichert = True

    return {
        "status": "ok",
        "text": user_text,
        "answer": ergebnis.get("antwort_text", ""),
        "auftrag_gespeichert": auftrag_gespeichert
    }

# --- API ENDPOINTS ---

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/kueche", response_class=HTMLResponse)
async def serve_kueche_ui():
    """Leitstand für Küche, Service & Reservierungen."""
    if os.path.exists("kueche.html"):
        with open("kueche.html", "r", encoding="utf-8") as f:
            return f.read()
    return HTMLResponse("<h1>Kueche-Ansicht folgt</h1>")

@app.get("/daten")
async def get_daten():
    return lade_daten()

@app.post("/auftrag")
async def neuer_direkt_auftrag(auftrag: DirektAuftrag):
    daten = lade_daten()
    neue_id = max([a["id"] for a in daten["bestellungen"]], default=0) + 1
    neuer_eintrag = {
        "id": neue_id,
        "zeit": datetime.now(ZoneInfo("Europe/Zagreb")).strftime("%H:%M"),
        "typ": auftrag.abteilung,
        "tisch": f"Tisch {auftrag.tisch}",
        "abteilung": auftrag.abteilung,
        "anliegen": auftrag.anliegen,
        "status": "Offen"
    }
    daten["bestellungen"].append(neuer_eintrag)
    speichere_daten(daten)
    return {
        "status": "ok",
        "answer": f"Vielen Dank! Ihr Wunsch für Tisch {auftrag.tisch} ({auftrag.anliegen}) wurde sofort an {auftrag.abteilung} gesendet."
    }

@app.post("/erledigt/{auftrag_id}")
async def auftrag_erledigt(auftrag_id: int):
    daten = lade_daten()
    for a in daten["bestellungen"]:
        if a["id"] == auftrag_id:
            a["status"] = "Erledigt"
    speichere_daten(daten)
    return {"status": "ok"}

@app.delete("/auftrag/{auftrag_id}")
async def auftrag_loeschen(auftrag_id: int):
    daten = lade_daten()
    daten["bestellungen"] = [a for a in daten["bestellungen"] if a["id"] != auftrag_id]
    speichere_daten(daten)
    return {"status": "ok"}

@app.post("/ask-text")
async def ask_text_endpoint(anfrage: TextAnfrage):
    if not anfrage.frage.strip():
        return {"status": "error", "text": "", "answer": "Bitte sagen oder wählen Sie Ihren Wunsch."}
    return verarbeite_gast_anfrage(anfrage.frage.strip(), anfrage.tisch, anfrage.sprache)

@app.post("/transcribe")
async def transcribe_endpoint(file: UploadFile = File(...), tisch: str = "5", sprache: str = "de-DE"):
    audio_bytes = await file.read()
    recognizer = sr.Recognizer()

    with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
        audio_data = recognizer.record(source)

    try:
        user_text = recognizer.recognize_google(audio_data, language=sprache)
    except sr.UnknownValueError:
        return {
            "status": "error",
            "text": "",
            "answer": "Ich habe Sie leider nicht verstanden. Bitte tippen Sie auf den roten Knopf und sprechen Sie noch einmal."
        }
    except sr.RequestError as e:
        return {
            "status": "error",
            "text": "",
            "answer": f"Technisches Problem bei der Spracherkennung: {e}"
        }

    return verarbeite_gast_anfrage(user_text, tisch, sprache)

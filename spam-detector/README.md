# JavaScript-Only Spam Detector

Pure JavaScript spam detector made by Ahmed Ali. It uses a Node.js backend, browser frontend, SMS/email datasets, a saved Naive Bayes model, and a weak context-rule layer for subtle spam.

## Run

```bash
cd ~/Downloads/spam-detector-js-final
npm start
```

Then open:

```text
http://127.0.0.1:5000/
```

## What improved

- Better UI with word counter and readiness meter
- 30-59% = Suspicious, 60%+ = Likely Spam
- Keeps the trained database/model as the main decision
- Adds weak context signals for subtle scams
- Does not automatically mark a message as spam just because it says things like "position we discussed"
- Shows why the message was flagged, including model score and context adjustment

## Example subtle message

```text
Hi, just checking if you are still interested in the position we discussed earlier. Please reply with your availability so we can continue.
```

The system should now treat this as suspicious because it has vague job wording, fake prior context, and reply bait, but it will not mark a specific, personalized recruiter email as spam by default.

## Retrain model

```bash
npm run train
```

The saved model is already included, so you only need `npm start` for normal use.


## Preserved Upgrade Notes

This version uses your original project structure and UI. It keeps the original datasets (`sms_spam.csv`, `email_spam.csv`) and adds the four new datasets:

- `normal_long.csv` = force-good normal messages
- `casual_short.csv` = force-good short friend messages
- `obvious_spam_extra.csv` = obvious spam
- `subtle_spam.csv` = less obvious spam/phishing

Normal and casual datasets are weighted higher to reduce false positives. Obvious and subtle spam are weighted to improve detection of both obvious and less obvious spam.

Run:

```bash
cd ~/Downloads/spam-detector-js-final-preserved-upgraded
npm start
```

Then open `http://127.0.0.1:5000/`.

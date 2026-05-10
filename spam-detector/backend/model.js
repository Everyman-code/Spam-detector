const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const DATA_DIR = path.join(ROOT, 'data');
const MODEL_PATH = path.join(ROOT, 'model', 'spam_detector_js.json');

function parseCsv(text) {
  const rows = [];
  let row = [];
  let value = '';
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    const next = text[i + 1];

    if (char === '"') {
      if (inQuotes && next === '"') {
        value += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
      continue;
    }

    if (char === ',' && !inQuotes) {
      row.push(value);
      value = '';
      continue;
    }

    if ((char === '\n' || char === '\r') && !inQuotes) {
      if (char === '\r' && next === '\n') i++;
      row.push(value);
      if (row.some(cell => cell.trim() !== '')) rows.push(row);
      row = [];
      value = '';
      continue;
    }

    value += char;
  }

  if (value.length || row.length) {
    row.push(value);
    if (row.some(cell => cell.trim() !== '')) rows.push(row);
  }

  return rows;
}

function normalizeLabel(label) {
  const value = String(label || '').trim().toLowerCase();
  if (value === 'spam' || value === '1') return 'spam';
  if (value === 'ham' || value === 'not spam' || value === 'not_spam' || value === '0') return 'not spam';
  return null;
}

function loadDataset(fileName, options = {}) {
  const sampleWeight = Number(options.weight || 1);
  const forcedLabel = options.forcedLabel || null;
  const filePath = path.join(DATA_DIR, fileName);
  let csv = fs.readFileSync(filePath, 'utf8');
  // Large email datasets can be slow in a pure JS demo, so we cap lines when requested.
  // This keeps the app fast while still training on thousands of examples.
  if (options.maxLines) {
    csv = csv.split(/\r?\n/).slice(0, options.maxLines).join('\n');
  }
  const rows = parseCsv(csv);
  const header = rows.shift().map(h => h.trim().toLowerCase());

  let labelIndex = header.findIndex(h => h === 'label' || h === 'v1' || h === 'label_num');
  let textIndex = header.findIndex(h => h === 'text' || h === 'message' || h === 'v2');

  if (fileName.includes('sms')) {
    labelIndex = header.indexOf('v1');
    textIndex = header.indexOf('v2');
  }

  if (fileName.includes('email')) {
    labelIndex = header.indexOf('label');
    textIndex = header.indexOf('text');
  }

  const samples = [];
  for (const row of rows) {
    const label = forcedLabel || normalizeLabel(row[labelIndex]);
    let message = String(row[textIndex] || '').trim();
    if (options.maxChars && message.length > options.maxChars) {
      message = message.slice(0, options.maxChars);
    }
    if (label && message) samples.push({ label, message, weight: sampleWeight, source: fileName });
    if (options.maxRows && samples.length >= options.maxRows) break;
  }

  console.log(`Loaded ${samples.length.toLocaleString()} rows from ${fileName}`);
  return samples;
}

function tokenize(message) {
  const clean = String(message)
    .toLowerCase()
    .replace(/https?:\/\/\S+/g, ' URLTOKEN ')
    .replace(/www\.\S+/g, ' URLTOKEN ')
    .replace(/\b\d+[\d.,]*\b/g, ' NUMTOKEN ')
    .replace(/[^a-z0-9$£€!?.]+/g, ' ')
    .trim();

  const words = clean.split(/\s+/).filter(Boolean).slice(0, 90);
  const tokens = [...words];

  for (let i = 0; i < words.length - 1; i++) tokens.push(`${words[i]}_${words[i + 1]}`);

  const original = String(message);
  const lower = original.toLowerCase();

  if (/[!?]{2,}/.test(original)) tokens.push('FEATURE_MANY_PUNCTUATION');
  if (/[A-Z]{5,}/.test(original)) tokens.push('FEATURE_LOUD_CAPS');
  if (/\d/.test(original)) tokens.push('FEATURE_HAS_NUMBER');
  if (/https?:\/\/|www\.|bit\.ly|tinyurl|t\.co/i.test(original)) tokens.push('FEATURE_HAS_LINK');
  if (/free|winner|claim|urgent|prize|cash|offer|reward|verify|suspended/i.test(original)) tokens.push('FEATURE_COMMON_SPAM_WORD');
  if (/bank|account|password|payment|invoice|delivery|package/i.test(lower)) tokens.push('FEATURE_ACCOUNT_OR_PAYMENT_THEME');
  if (/reply|respond|get back|availability|confirm/i.test(lower)) tokens.push('FEATURE_REPLY_OR_CONFIRMATION_REQUEST');
  if (/position|job|opportunity|remote|hiring|candidate|interview/i.test(lower)) tokens.push('FEATURE_JOB_RECRUITING_THEME');
  if (/\b(yo|bro|homie|dawg|bruh|fam|wya|rn|pls)\b|hop on|join call|send hw|come gym|check discord|join lobby|run game/i.test(lower)) tokens.push('FEATURE_CASUAL_FRIEND_TEXT');
  if (/assignment|homework|library|class|notes|project|meeting|slides|teacher|study|gym|campus/i.test(lower)) tokens.push('FEATURE_NORMAL_SCHOOL_WORK_CONTEXT');

  return tokens;
}

function makeSplit(samples, testRatio = 0.2) {
  const arr = [...samples];
  let seed = 42;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };

  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }

  const testSize = Math.floor(arr.length * testRatio);
  return { test: arr.slice(0, testSize), train: arr.slice(testSize) };
}

function trainNaiveBayes(samples) {
  const classes = ['not spam', 'spam'];
  const docs = { 'not spam': 0, spam: 0 };
  const tokenCounts = { 'not spam': Object.create(null), spam: Object.create(null) };
  const totalTokens = { 'not spam': 0, spam: 0 };
  const vocabulary = new Set();

  for (const sample of samples) {
    const weight = Number(sample.weight || 1);
    docs[sample.label] += weight;
    for (const token of tokenize(sample.message)) {
      vocabulary.add(token);
      tokenCounts[sample.label][token] = (tokenCounts[sample.label][token] || 0) + weight;
      totalTokens[sample.label] += weight;
    }
  }

  return {
    algorithm: 'Multinomial Naive Bayes + context rules - pure JavaScript',
    classes,
    docs,
    tokenCounts,
    totalTokens,
    vocabularySize: vocabulary.size,
    totalDocs: docs['not spam'] + docs.spam,
    createdAt: new Date().toISOString()
  };
}

function countMatches(text, patterns) {
  return patterns.reduce((total, pattern) => total + (pattern.test(text) ? 1 : 0), 0);
}

function contextAdjustment(message, baseProbability) {
  const text = String(message || '').trim();
  const lower = text.toLowerCase();
  const words = lower.split(/\s+/).filter(Boolean);
  const reasons = [];
  let adjustment = 0;

  const casualFriend = /\b(yo|bro|homie|dawg|bruh|fam|wya|rn|pls)\b|hop on|join call|send hw|come gym|check discord|join lobby|run game|pull up|my bad/i.test(lower);
  const everydayContext = /assignment|homework|library|class|notes|project|meeting|slides|teacher|study|gym|campus|tomorrow|today|later/i.test(lower);

  const hasLink = /https?:\/\/|www\.|bit\.ly|tinyurl|t\.co|\.com\b|\.net\b|\.org\b/i.test(text);
  const hasMoney = /\$|£|€|\bmoney\b|\bcash\b|\bprize\b|\breward\b|\bgift card\b|\bearn\b|\bpaid\b|\bpayment\b/i.test(lower);
  const hasUrgency = /urgent|immediately|asap|final notice|limited time|expires?|within 24 hours|right away|avoid cancellation|avoid suspension/i.test(lower);
  const asksInfo = /verify|confirm|update|provide|send|share|full name|address|password|code|otp|payment method|bank|card|details/i.test(lower);

  const fakeContext = /we discussed|as discussed|following up|still interested|checking if you(?:'| a)re still interested|your recent request|recent activity|we attempted|quick follow[- ]?up/i.test(lower);
  const jobTheme = /position|job|role|opportunity|remote|hiring|candidate|interview|availability|onboarding|recruiter/i.test(lower);
  const replyBait = /please reply|reply with|respond with|get back to me|send your availability|confirm your availability|let me know if you are interested/i.test(lower);
  const vagueJob = countMatches(lower, [/\bposition\b/i, /\bopportunity\b/i, /\bavailability\b/i, /\bcontinue\b/i, /\bmove forward\b/i, /\bproceed\b/i]);

  const specificCompanyOrRole = /\b(inc|ltd|llc|corp|corporation|university|college|school|google|microsoft|amazon|apple|meta|tesla|shopify|software engineer|developer|intern|manager|assistant|analyst|designer)\b/i.test(lower);
  const personalGreeting = /\bhi\s+[a-z]{2,}|\bhello\s+[a-z]{2,}|\bdear\s+[a-z]{2,}/i.test(lower) && !/^\s*(hi|hello|dear)\s*(there|user|customer|client)[,!.\s]/i.test(lower);

  if (casualFriend && words.length <= 10 && !hasLink && !hasMoney) {
    adjustment -= 22;
    reasons.push('short casual friend-style message');
  }
  if (everydayContext && !hasLink && !hasMoney && !hasUrgency) {
    adjustment -= 12;
    reasons.push('normal school/work/friend context');
  }

  if (hasLink) {
    adjustment += 12;
    reasons.push('contains a link or web address');
  }
  if (hasMoney) {
    adjustment += 10;
    reasons.push('mentions money, rewards, payment, or prizes');
  }
  if (hasUrgency) {
    adjustment += 10;
    reasons.push('uses urgency or pressure');
  }
  if (asksInfo) {
    adjustment += 10;
    reasons.push('asks to verify, confirm, update, or provide information');
  }
  if (fakeContext) {
    adjustment += 8;
    reasons.push('implies previous context without giving clear details');
  }
  if (jobTheme && replyBait) {
    adjustment += 10;
    reasons.push('job/recruiting message asks for a reply or availability');
  }
  if (jobTheme && vagueJob >= 2 && !specificCompanyOrRole) {
    adjustment += 10;
    reasons.push('job/recruiting wording is vague and lacks a company or exact role');
  }
  if (words.length < 12 && !casualFriend) {
    adjustment += 4;
    reasons.push('very short message gives limited context');
  }

  if (personalGreeting) {
    adjustment -= 4;
    reasons.push('has a more personal greeting');
  }
  if (specificCompanyOrRole) {
    adjustment -= 8;
    reasons.push('includes a specific company, institution, or role detail');
  }
  if (/meeting|class|assignment|project|calendar|library|tomorrow|today|friday|monday|notes/i.test(lower) && !hasLink && !hasMoney) {
    adjustment -= 6;
    reasons.push('contains normal school/work context');
  }

  // Keep rules as a helper, not the boss. This avoids ruining legitimate messages.
  adjustment = Math.max(-35, Math.min(35, adjustment));

  const adjusted = Math.max(0.01, Math.min(99.99, baseProbability + adjustment));
  return {
    adjustment: Math.round(adjustment * 100) / 100,
    probability: Math.round(adjusted * 100) / 100,
    reasons: reasons.slice(0, 6)
  };
}

function riskBand(probability) {
  if (probability >= 60) return 'Likely Spam';
  if (probability >= 30) return 'Suspicious';
  return 'Likely Safe';
}

function predictMessage(model, message) {
  const tokens = tokenize(message);
  const scores = {};

  for (const cls of model.classes) {
    const prior = Math.log((model.docs[cls] + 1) / (model.totalDocs + model.classes.length));
    let score = prior;

    for (const token of tokens) {
      const count = model.tokenCounts[cls][token] || 0;
      const probability = (count + 1) / (model.totalTokens[cls] + model.vocabularySize);
      score += Math.log(probability);
    }
    scores[cls] = score;
  }

  const maxScore = Math.max(scores.spam, scores['not spam']);
  const spamExp = Math.exp(scores.spam - maxScore);
  const hamExp = Math.exp(scores['not spam'] - maxScore);
  const baseProbability = (spamExp / (spamExp + hamExp)) * 100;
  const context = contextAdjustment(message, baseProbability);
  const finalProbability = context.probability;
  const label = riskBand(finalProbability);
  const isSpam = finalProbability >= 60;

  return {
    message,
    label,
    is_spam: isSpam,
    spam_probability: finalProbability,
    base_spam_probability: Math.round(baseProbability * 100) / 100,
    rule_adjustment: context.adjustment,
    confidence: Math.round(Math.max(finalProbability / 100, 1 - finalProbability / 100) * 10000) / 100,
    reasons: context.reasons,
    model: 'Pure JavaScript Naive Bayes + weighted normal/casual + subtle spam rules'
  };
}

function evaluate(model, samples) {
  samples = samples.slice(0, 1200);
  const matrix = { tp: 0, tn: 0, fp: 0, fn: 0 };

  for (const sample of samples) {
    const prediction = predictMessage(model, sample.message);
    if (sample.label === 'spam' && prediction.spam_probability >= 50) matrix.tp++;
    else if (sample.label === 'spam' && prediction.spam_probability < 50) matrix.fn++;
    else if (sample.label === 'not spam' && prediction.spam_probability >= 50) matrix.fp++;
    else matrix.tn++;
  }

  const total = samples.length || 1;
  const accuracy = (matrix.tp + matrix.tn) / total;
  const precision = matrix.tp / Math.max(1, matrix.tp + matrix.fp);
  const recall = matrix.tp / Math.max(1, matrix.tp + matrix.fn);
  const f1 = (2 * precision * recall) / Math.max(0.000001, precision + recall);

  return {
    accuracy: Math.round(accuracy * 10000) / 100,
    precision: Math.round(precision * 10000) / 100,
    recall: Math.round(recall * 10000) / 100,
    f1: Math.round(f1 * 10000) / 100,
    matrix
  };
}

function trainAndSave(force = false) {
  if (!force && fs.existsSync(MODEL_PATH)) return loadModel();

  const samples = [
    // Original real-ish datasets from your old project.
    ...loadDataset('sms_spam.csv', { weight: 1 }),
    ...loadDataset('email_spam.csv', { weight: 1, maxRows: 1200, maxLines: 3000, maxChars: 1200 }),

    // New force-good datasets. These are weighted higher to reduce false positives,
    // especially for casual short texts like "yo bro hop on rn".
    ...loadDataset('normal_long.csv', { forcedLabel: 'not spam', weight: 2.2 }),
    ...loadDataset('casual_short.csv', { forcedLabel: 'not spam', weight: 3.0 }),

    // New force-bad datasets. These help the model learn obvious and subtle spam.
    ...loadDataset('obvious_spam_extra.csv', { forcedLabel: 'spam', weight: 1.4 }),
    ...loadDataset('subtle_spam.csv', { forcedLabel: 'spam', weight: 1.8 })
  ];

  const { train, test } = makeSplit(samples);
  const model = trainNaiveBayes(train);
  model.metrics = evaluate(model, test);

  fs.mkdirSync(path.dirname(MODEL_PATH), { recursive: true });
  fs.writeFileSync(MODEL_PATH, JSON.stringify(model));

  console.log('\nJavaScript model trained successfully.');
  console.log(`Accuracy: ${model.metrics.accuracy}%`);
  console.log(`Precision: ${model.metrics.precision}%`);
  console.log(`Recall: ${model.metrics.recall}%`);
  console.log(`F1: ${model.metrics.f1}%`);
  console.log(`Saved model to: ${MODEL_PATH}\n`);

  return model;
}

function loadModel() {
  if (!fs.existsSync(MODEL_PATH)) return null;
  return JSON.parse(fs.readFileSync(MODEL_PATH, 'utf8'));
}

module.exports = { trainAndSave, loadModel, predictMessage };

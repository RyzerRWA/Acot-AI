module.exports = (_output, context) => {
  const { observation: row, checks } = context.vars;
  const issues = [];
  const normalize = text => text.toLowerCase().replace(/\b(\d+)[-\s]+days?\b/g, "$1 days");
  const answer = normalize(row.answer || "");
  if (row.error || row.http_status !== 200 || !answer) issues.push("incomplete stream");
  if (checks.singleSentence) {
    const segmenter = new Intl.Segmenter(row.language === "Hindi" ? "hi" : "en", { granularity: "sentence" });
    const sentences = [...segmenter.segment(row.answer || "")].filter(item => item.segment.trim());
    if (sentences.length !== 1) issues.push("answer does not meet the one-sentence requirement");
  }
  for (const value of checks.contains || []) {
    if (!answer.includes(normalize(value))) issues.push(`missing ${value}`);
  }
  for (const value of checks.forbids || []) {
    if (answer.includes(normalize(value))) issues.push(`unexpected ${value}`);
  }
  const { projects = [], transactions = [] } = row.data || {};
  if (checks.noProjects && projects.length) issues.push("unexpected project cards");
  if (checks.hasProjects && !projects.length) issues.push("missing project cards");
  if (checks.noTransactions && transactions.length) issues.push("unexpected sale records");
  if (checks.transactionBeds !== undefined
      && (!transactions.length || transactions.some(transaction => transaction.bedrooms !== checks.transactionBeds))) {
    issues.push("sale cohort had wrong bedroom type or no sale records");
  }
  return { pass: issues.length === 0, score: issues.length ? 0 : 1, reason: issues.join("; ") || "checks passed" };
};

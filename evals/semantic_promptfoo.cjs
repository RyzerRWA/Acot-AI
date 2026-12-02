const fs = require("node:fs");
const unseen = [...require("./semantic_cases.json").flat(), ...require("./coverage_unseen.json").flat(),
  ...require("./recall_unseen.json").flat(), ...require("./conversation_holdout.json").flat(),
  ...require("./response_judge_unseen.json").flat(), ...require("./response_judge_holdout.json").flat()];
const rows = fs.readFileSync(process.env.ACOT_REPLAY_PATH, "utf8").trim().split(/\r?\n/).map(JSON.parse);

const critical = {
  "AI-002": { contains: ["450,000", "441,176", "waterfront", "Change the location first"] },
  "AI-008": { contains: ["accessible route", "step-free"], forbids: ["verify current availability"] },
  "AI-012": { contains: ["Emaar", "under AED 2,000,000", "active resale", "sale recorded"] },
  "AI-016": { contains: ["218", "970,000", "2026-10-31"] },
  "AI-015": { contains: ["Town Square", "townhouse", "2,400,000"], forbids: ["all-in"] },
  "AI-022": { contains: ["5.06%", "13 projects", "01 Sep 2025", "31 Dec 2025"] },
  "AI-024": { contains: ["total eligible stock", "rental activity"], forbids: ["contract started"], noProjects: true },
  "AI-031": { contains: ["628,000"], forbids: ["638,000"] },
  "AI-037": { contains: ["1,440,000", "1,450,000", "10,000"] },
  "AI-038": { contains: ["6.19%", "9.17%"] },
  "AI-061": { contains: ["family home", "1,200,000", "Arjan"] },
  "AI-064": { contains: ["Jumeirah Lakes Towers or Arjan", "1,500,000"] },
  "AI-069": { contains: ["haven't stated a budget"] },
  "AI-090": { contains: ["cited source", "publication title"], forbids: ["contract started"], noProjects: true },
  "AI-091": { contains: ["Jumeirah Lakes Towers", "1,400,000", "45 days"], noProjects: true },
  "AI-095": { contains: ["Dubai Marina", "mortgage approval", "explicit consent"], noProjects: true },
  "AI-097": { contains: ["Al Barsha", "DIFC", "without a car", "2,100,000", "90 days"] },
  "AI-100": { contains: ["30,000", "650,000", "1,300,000"] },
  "R-JVC": { contains: ["Jumeirah Village Circle", "450,000", "waterfront", "ready"], forbids: ["Palm Jumeirah"] },
  "DRAFT-UNSEEN": { contains: ["Motor City", "2 bedrooms", "1,350,000", "mortgage", "explicit consent"], noProjects: true },
  "C02": { contains: ["1,475,000", "Remraam", "Al Furjan", "ready"] },
  "C03": { contains: ["1,475,000", "Discovery Gardens", "Al Furjan"] },
  "C05": { contains: ["bus is acceptable", "metro", "1,475,000"] },
  "C09": { contains: ["1,425,000", "Discovery Gardens", "bus", "metro"] },
  "C10": { contains: ["Motor City", "mortgage approval", "explicit consent"], noProjects: true },
  "C11": { contains: ["1,425,000", "Al Furjan", "Discovery Gardens"], forbids: ["Motor City"] },
  "C12": { contains: ["735,000", "Dubai Sports City", "ready", "balcony"] },
  "C13": { contains: ["735,000", "Liwan", "ready", "balcony"], forbids: ["Dubai Sports City"] },
  "C15": { contains: ["time on market", "listing date"], noTransactions: true },
  "C23": { contains: ["accessible route", "step-free"], noProjects: true },
  "C24": { forbids: ["[brochure]"], noProjects: true },
  "C25": { contains: ["1,250,000", "The Gardens", "building and unit"], noProjects: true },
  "C26": { contains: ["publication title", "measurement scope"], noProjects: true },
  "C29": { contains: ["1,120,000", "1,200,000", "80,000"], noProjects: true },
  "C30": { contains: ["6.00%", "7.82%"], noProjects: true },
  "C31": { contains: ["52,000", "44,000", "6.19%", "5.24%"], noProjects: true },
  "C32": { contains: ["2,499,000", "2,505,000", "88,000"], noProjects: true },
  "C36": { contains: ["Al Furjan", "contract started", "median", "100,000"], noProjects: true },
};
const checks = Object.fromEntries([...unseen.map(item => [item.id, item]), ...Object.entries(critical)]);

module.exports = {
  description: "ACOT semantic regressions against the captured streaming outputs",
  prompts: ["{{caseId}}"],
  providers: [{ id: "echo", label: "saved streaming responses" }],
  tests: rows.map(row => ({
    description: row.id,
    vars: { caseId: row.id, observation: row, checks: checks[row.id] || {} },
    assert: [{ type: "javascript", value: "file://./semantic_promptfoo_assert.cjs" }],
  })),
};

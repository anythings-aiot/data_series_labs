const KIND_LABELS = { number: "数值", text: "文本", empty: "空列" };

export function kindLabel(kind) {
  return KIND_LABELS[kind] || kind;
}

export function parseCsv(text) {
  const content = text.replace(/^\ufeff/, "");
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;

  for (let i = 0; i < content.length; i += 1) {
    const ch = content[i];
    if (quoted) {
      if (ch === '"') {
        if (content[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          quoted = false;
        }
      } else {
        field += ch;
      }
      continue;
    }
    if (ch === '"') {
      quoted = true;
    } else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && content[i + 1] === "\n") i += 1;
      row.push(field);
      field = "";
      rows.push(row);
      row = [];
    } else {
      field += ch;
    }
  }
  if (field !== "" || row.length) {
    row.push(field);
    rows.push(row);
  }
  return rows.filter((cells) => cells.some((cell) => cell.trim() !== ""));
}

function isNumber(text) {
  if (!text) return false;
  return Number.isFinite(Number(text));
}

export function analyzeColumns(rows) {
  const header = rows[0].map((name, index) => name.trim() || `列${index + 1}`);
  const body = rows.slice(1);
  const columns = header.map((name, index) => {
    let numeric = 0;
    let valid = 0;
    for (const row of body) {
      const raw = (row[index] ?? "").trim();
      if (!raw) continue;
      valid += 1;
      if (isNumber(raw)) numeric += 1;
    }
    const kind = valid === 0 ? "empty" : numeric / valid >= 0.8 ? "number" : "text";
    return { index, name, kind, numeric, valid };
  });
  return { header, body, columns };
}

export function pickDefaultColumns(columns) {
  const numeric = columns.filter((column) => column.kind === "number");
  const timeIndex = columns.length ? columns[0].index : 0;
  let valueIndex = timeIndex;
  if (numeric.length) {
    const afterTime = numeric.find((column) => column.index !== timeIndex);
    valueIndex = (afterTime || numeric[numeric.length - 1]).index;
  } else if (columns.length > 1) {
    valueIndex = 1;
  }
  return { timeIndex, valueIndex };
}

export function countValid(body, valueIndex) {
  let valid = 0;
  let missing = 0;
  for (const row of body) {
    const raw = (row[valueIndex] ?? "").trim();
    if (!raw) {
      missing += 1;
      continue;
    }
    if (isNumber(raw)) valid += 1;
    else missing += 1;
  }
  return { valid, missing };
}

export function buildSeriesPayload(body, header, timeIndex, valueIndex, seriesName) {
  return {
    source: "csv",
    series: {
      t: body.map((row) => (row[timeIndex] ?? "").trim()),
      y: body.map((row) => {
        const raw = (row[valueIndex] ?? "").trim();
        if (!raw) return null;
        const num = Number(raw);
        return Number.isFinite(num) ? num : null;
      }),
      time_label: header[timeIndex] ?? "",
      value_label: header[valueIndex] ?? "",
      series_name: (seriesName || "").trim() || "实测值",
    },
  };
}

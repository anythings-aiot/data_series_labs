async function request(url, options = {}) {
  const response = await fetch(url, options);
  let data;
  try {
    data = await response.json();
  } catch {
    data = { error: { message: `响应不是合法 JSON（HTTP ${response.status}）` } };
  }
  if (!response.ok) {
    throw new Error(data?.error?.message || `请求失败（HTTP ${response.status}）`);
  }
  return data;
}

export function fetchDefaults() {
  return request("/api/defaults");
}

export function postGenerate(payload) {
  return request("/api/generate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function postForecast(payload) {
  return request("/api/forecast", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

/* Shows the screens that the server sends, one after another. All study logic is on the server. */
const root = document.getElementById("study");
const offline = document.getElementById("offline");
const escapeHtml = (value) => {
  const node = document.createElement("span");
  node.textContent = value;
  return node.innerHTML;
};
const page = (html) => `<div class="page">${html}</div>`;
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

class NeedLogin extends Error {
  constructor() { super("You are no longer logged in."); }
}

/* Sends a request and repeats it while the connection fails. Repeated requests are harmless,
   because the server stores each answer once. */
async function call(path, body) {
  for (let attempt = 0; ; attempt += 1) {
    let response = null;
    try {
      response = await fetch(path, body === undefined ? {} : {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
      });
    } catch { /* offline: wait and repeat below */ }
    if (response && response.status === 401) throw new NeedLogin();
    offline.hidden = Boolean(response && response.status < 500);
    if (response && response.ok) return response;
    if (response && response.status < 500) throw new Error((await response.json()).detail || "Request refused");
    await pause(Math.min(1000 * 2 ** attempt, 15000));
  }
}
const json = async (path, body) => (await call(path, body)).json();
const photo = async (path) => URL.createObjectURL(await (await call(path)).blob());

async function run(timeline) {
  root.replaceChildren();
  const jsPsych = initJsPsych({ display_element: "study" });
  await jsPsych.run(timeline);
  return jsPsych.data.get().last(1).values()[0];
}

const form = (html, button) => run([{
  type: jsPsychSurveyHtmlForm, html: page(html), button_label: button, autofocus: "",
}]).then((data) => data.response);

function field(item) {
  const required = item.optional ? "" : "required";
  const name = `name="${escapeHtml(item.id)}"`;
  let input;
  if (item.type === "check") return `<label><input type="checkbox" ${name} value="yes" ${required}> ${escapeHtml(item.text)}</label>`;
  if (item.type === "select") {
    const options = item.options.map((o) => `<option>${escapeHtml(o)}</option>`).join("");
    input = `<select ${name} ${required}><option value="">Please choose</option>${options}</select>`;
  } else if (item.type === "text") input = `<textarea ${name} maxlength="1000" ${required}></textarea>`;
  else input = `<input type="number" ${name} min="${Number(item.min)}" max="${Number(item.max)}" ${required}>`;
  return `<label>${escapeHtml(item.text)}${input}</label>`;
}

const STYLES = {
  none: "You see the original photos.",
  blur: "The photos are blurred.",
  pixelate: "The photos are shown as coarse squares.",
  lines: "The photos are shown as line drawings.",
  silhouette: "The photos are shown as flat coloured shapes.",
};

async function showBlock(screen) {
  const loading = Promise.all(screen.trials.map(async (trial) => {
    trial.photo = await photo(`/api/photo/${trial.token}`);
    if (trial.revealed) trial.original = await photo(`/api/original/${trial.token}`);
  }));
  const revealable = screen.style !== "none" && screen.reveal_cost !== null;
  const lines = [STYLES[screen.style]];
  if (revealable) lines.push(`Showing an original costs ${screen.reveal_cost} points.`);
  if (!screen.show_advice) lines.push("There is no AI advice in this block.");
  else if (screen.show_uncertainty) lines.push("The AI also lists other plausible answers and marks uncertain advice.");
  else lines.push("The AI gives one answer.");
  await run([{
    type: jsPsychHtmlButtonResponse, choices: ["Start"],
    stimulus: page(`<h1>${screen.practice ? "Practice" : `Block ${screen.position} of ${screen.blocks}`}</h1>
      <p>${lines.join("</p><p>")}</p><p>${screen.total} photos. Keys: F to flag, J to not flag${revealable ? ", R to show the original" : ""}.</p>`),
  }]);
  await loading;
  const onReveal = async (trial, time) => {
    await call("/api/reveal", { token: trial.token, time_ms: time });
    return photo(`/api/original/${trial.token}`);
  };
  const onAnswer = (trial, flagged, time, hidden) =>
    json("/api/answer", { token: trial.token, time_ms: time, flagged, hidden_ms: hidden });
  await run(screen.trials.map((trial) => ({
    type: jsPsychReview, trial, block: screen, on_reveal: onReveal, on_answer: onAnswer,
  })));
  screen.trials.forEach((trial) => URL.revokeObjectURL(trial.photo));
  root.innerHTML = page("<p>Preparing the next part. This takes a few seconds.</p>");
  return json("/api/screen");
}

async function showSurvey(screen) {
  const data = await run([{
    type: jsPsychSurveyLikert, preamble: page(screen.intro), scale_width: 760,
    questions: screen.items.map((item) => ({ prompt: escapeHtml(item.text), name: item.id, labels: screen.scale.map(escapeHtml), required: true })),
  }]);
  const missing = screen.missing_option ? screen.scale.length - 1 : -1;
  const answers = Object.fromEntries(Object.entries(data.response)
    .map(([id, value]) => [id, value === missing ? null : value + 1]));
  return json("/api/step", { step: screen.step, answers });
}

const showForm = async (screen) => {
  const answers = await form(`${screen.intro || ""}${screen.items.map(field).join("")}`, screen.button || "Continue");
  return json("/api/step", { step: screen.step, answers });
};

/* The views come in random order, so that no position is preferred. */
async function showChoice(screen) {
  const option = (o) => `<label class="option"><input type="radio" name="setup" value="${Number(o.value)}" required>
    <span>${STYLES[o.style]} ${o.show_uncertainty ? "The AI lists other plausible answers and marks uncertain advice." : "The AI gives one answer."}
    Showing an original costs ${Number(o.reveal_cost)} points.</span>${o.examples.map((url) => `<img alt="Example" src="${escapeHtml(url)}">`).join("")}</label>`;
  const answers = await form(`${screen.html}${screen.options.map(option).join("")}`, "Continue");
  return json("/api/step", { step: screen.step, answers: { setup: Number(answers.setup) } });
}

const show = {
  choice: showChoice,
  consent: showForm,
  form: showForm,
  survey: showSurvey,
  block: showBlock,
  text: async (screen) => {
    if (screen.final) { root.innerHTML = page(screen.html); return null; }
    await run([{ type: jsPsychHtmlButtonResponse, stimulus: page(screen.html), choices: ["Continue"] }]);
    return json("/api/step", { step: screen.step, answers: {} });
  },
};

async function login() {
  let note = "";
  for (;;) {
    const first = await form(`<h1>Photo review study</h1><p>Please enter your university e-mail address. We send you a login code.</p>
      <label>E-mail address<input name="email" type="email" required autocomplete="email"></label><p class="error" role="alert">${note}</p>`, "Send code");
    try {
      const { email } = await json("/api/login", { email: first.email });
      const second = await form(`<h1>Enter your code</h1><p>We sent a code to ${escapeHtml(email)}. It is valid for 20 minutes.</p>
        <label>Code<input name="code" inputmode="numeric" pattern="[0-9]{6}" maxlength="6" required autocomplete="one-time-code"></label>`, "Log in");
      await json("/api/verify", { email, code: second.code });
      return;
    } catch (error) { note = escapeHtml(error.message); }
  }
}

function showError(error) {
  root.innerHTML = page(`<h1>Something went wrong</h1><p>${escapeHtml(error.message)}</p><p>Please reload the page. Your progress is saved.</p>`);
}
/* Errors inside a trial do not reach main(). */
window.addEventListener("unhandledrejection", (event) => showError(event.reason));

async function main() {
  await run([{
    type: jsPsychBrowserCheck, features: ["width", "mobile"],
    inclusion_function: (data) => data.width >= 900 && !data.mobile,
    exclusion_message: () => page("<h1>Please use a computer</h1><p>This study needs a laptop or desktop computer and a browser window that is at least 900 pixels wide.</p>"),
  }]);
  let screen = null;
  for (;;) {
    try {
      screen = screen === null ? await json("/api/screen") : await show[screen.screen](screen);
      if (screen === null) return;
    } catch (error) {
      if (error instanceof NeedLogin) { await login(); screen = null; continue; }
      showError(error);
      return;
    }
  }
}
main();

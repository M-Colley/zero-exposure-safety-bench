"use strict";
/* jsPsych plugin for one review trial: masked photo, AI advice, reveal button and decision. */
var jsPsychReview = (() => {
  const info = {
    name: "review",
    version: "1.0.0",
    parameters: {
      trial: { type: jsPsychModule.ParameterType.OBJECT },
      block: { type: jsPsychModule.ParameterType.OBJECT },
      on_reveal: { type: jsPsychModule.ParameterType.FUNCTION },
      on_answer: { type: jsPsychModule.ParameterType.FUNCTION },
    },
    data: {},
  };

  const text = (tag, content, className) => {
    const node = document.createElement(tag);
    node.textContent = content;
    if (className) node.className = className;
    return node;
  };
  const SHOWN = 5; // plausible answers in the list; the rest is counted
  const decision = (flag) => (flag ? "Flag" : "Do not flag");

  const panel = (title, ...children) => {
    const box = document.createElement("section");
    box.className = "panel";
    box.append(text("h2", title), ...children);
    return box;
  };

  const advicePanel = (trial, block) => {
    const main = text("div", "", "advice");
    main.append(text("strong", trial.advice.name), text("span", decision(trial.advice.flag)));
    const parts = [main];
    if (block.show_uncertainty) {
      if (trial.plausible.length) {
        const list = document.createElement("ul");
        trial.plausible.slice(0, SHOWN).forEach((p) => list.append(text("li", `${p.name} (${decision(p.flag).toLowerCase()})`)));
        if (trial.plausible.length > SHOWN) list.append(text("li", `and ${trial.plausible.length - SHOWN} more`));
        parts.push(text("div", "Also plausible:"), list);
      } else {
        parts.push(text("div", "No other answer is plausible."));
      }
      if (trial.uncertain) parts.push(text("div", "Uncertain: the plausible answers need different decisions.", "uncertain"));
    }
    return panel("AI advice (the AI sees the original photo)", ...parts);
  };

  const targetPanel = (targets) => {
    const list = text("ul", "", "targets");
    targets.forEach((name) => list.append(text("li", name)));
    return panel("Target list: flag these", list);
  };

  class ReviewPlugin {
    constructor(jsPsych) { this.jsPsych = jsPsych; }

    /* jsPsych ends a trial when a promise returned by trial() resolves, so none is returned. */
    trial(display, parameters) { void this.show(display, parameters); }

    async show(display, { trial, block, on_reveal, on_answer }) {
      const button = (label, className, disabled) => {
        const node = text("button", label, `jspsych-btn ${className}`);
        node.disabled = disabled;
        return node;
      };
      const root = text("div", "", "review");
      const header = document.createElement("header");
      header.append(
        text("span", block.practice ? "Practice" : `Block ${block.position} of ${block.blocks}`),
        text("span", `Photo ${trial.number} of ${block.total}`),
      );

      const image = new Image();
      image.alt = "Photo to review";
      image.src = trial.original || trial.photo;
      const frame = text("div", "", "photo");
      frame.append(image);

      const flag = button("Flag (F)", "flag", true);
      const clear = button("Do not flag (J)", "clear", true);
      const actions = text("div", "", "actions");
      actions.append(flag, clear);
      const left = document.createElement("div");
      left.append(frame, actions);

      let reveal = null;
      if (block.style !== "none" && block.reveal_cost !== null) {
        reveal = button(`Show original (R): costs ${block.reveal_cost} points`, "reveal", true);
        const row = text("div", "", "actions");
        row.append(reveal);
        left.append(row);
      }

      const right = document.createElement("div");
      // The target list comes first, because its height does not change between trials.
      right.append(targetPanel(block.targets));
      if (block.show_advice) right.append(advicePanel(trial, block));
      const feedback = text("div", "", "feedback");
      feedback.setAttribute("aria-live", "polite");
      root.append(header, left, right, feedback);
      display.replaceChildren(root);

      await image.decode().catch(() => undefined);
      await new Promise((resolve) => requestAnimationFrame(resolve));
      const onset = performance.now();
      flag.disabled = clear.disabled = false;
      if (reveal) reveal.disabled = Boolean(trial.original);

      let hidden = 0;
      let hiddenSince = null;
      const track = () => {
        if (document.hidden) hiddenSince = performance.now();
        else if (hiddenSince !== null) { hidden += performance.now() - hiddenSince; hiddenSince = null; }
      };
      document.addEventListener("visibilitychange", track);

      let answered = false;
      const showOriginal = async () => {
        if (answered || !reveal || reveal.disabled) return;
        reveal.disabled = true;
        const url = await on_reveal(trial, performance.now() - onset);
        if (!answered) image.src = url;
      };
      const finish = () => {
        document.removeEventListener("keydown", onKey);
        document.removeEventListener("visibilitychange", track);
        this.jsPsych.finishTrial({});
      };
      const answer = async (flagged) => {
        if (answered) return;
        answered = true;
        const time = performance.now() - onset;
        [flag, clear, reveal].forEach((node) => { if (node) node.disabled = true; });
        const result = await on_answer(trial, flagged, time, hidden);
        if (result.correct === undefined) { finish(); return; }
        const next = button("Next photo", "next", false);
        next.addEventListener("click", finish);
        feedback.append(
          `${result.correct ? "Correct." : "Wrong."} This is: ${result.name}. ` +
          `It is ${result.flag ? "" : "not "}on the target list. `, next);
        next.focus();
      };
      const onKey = (event) => {
        if (event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;
        const key = event.key.toLowerCase();
        if (key === "f") answer(true);
        else if (key === "j") answer(false);
        else if (key === "r") showOriginal();
      };
      flag.addEventListener("click", () => answer(true));
      clear.addEventListener("click", () => answer(false));
      if (reveal) reveal.addEventListener("click", showOriginal);
      document.addEventListener("keydown", onKey);
    }
  }
  ReviewPlugin.info = info;
  return ReviewPlugin;
})();

// Generation demo for the reasoning section: shows the model's real output for a CEDAR pair,
// streamed word by word, ending in the verdict (forged = red, genuine = green).
(function () {
  const PROMPT = "You are assisting with mail-ballot signature verification. The first image is a known genuine reference signature from a voter. The second image is a questioned signature. Compare overall shape, letter forms, slant, proportions, and pen rhythm. First compare the two signatures in two or three short sentences, naming the specific features that match or differ. Then write a final line 'Answer: genuine' if the questioned signature was written by the same person, or 'Answer: forged' if it was not.";
  // Real completions (results/*_test_preds.jsonl), CEDAR test writer 49.
  const EX = {
    forged: {
      ref: 'static/img/w49_ref_f.png', query: 'static/img/w49_forged.png', verdict: 'forged',
      rl9: "The two signatures differ significantly in letter forms and proportions. The first image shows “Jiang Li” with a connected, flowing script where the “J” has a sharp hook and the “g” is tall and integrated. The second image displays a more stylized, upright “J” with a rounded base, and the “i” in “Li” is taller and less connected to the rest of the name. The slant and rhythm are inconsistent between the two.",
      rl2: "The first signature has a relatively straight vertical stroke and a clean, consistent shape. The second signature features a completely different, erratic 'J' and 'y' shape with a heavy, looping bottom. There is no resemblance in letter formation or overall structure.",
    },
    genuine: {
      ref: 'static/img/w49_ref_g.png', query: 'static/img/w49_genuine.png', verdict: 'genuine',
      rl9: "The two signatures are identical in every visible detail — the “J” has the same loop and stroke, “iang” is written with matching cursive flow and letter spacing, and “Li” shares the same vertical alignment and pen pressure. No differences in slant, proportion, or rhythm are present.",
      rl2: "The two signatures are nearly identical in overall shape, letter forms, and pen rhythm. Both have the same \"Jiang Li\" signature with a large, sweeping \"J\" and a sharp \"Li\". There are no discernible differences in slant, proportions, or any other features.",
    },
  };
  const reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
  function stream(el, text, verdictEl, done) {  // word by word, then reveal the verdict
    clearInterval(el._timer); el.textContent = ''; if (verdictEl) verdictEl.classList.remove('show');
    const words = text.split(' ');
    if (reduced()) { el.textContent = text; if (verdictEl) verdictEl.classList.add('show'); done && done(); return; }
    let i = 0; el.classList.add('typing');
    el._timer = setInterval(() => {
      el.textContent += (i ? ' ' : '') + words[i++];
      if (i >= words.length) {
        clearInterval(el._timer); el.classList.remove('typing');
        setTimeout(() => { if (verdictEl) verdictEl.classList.add('show'); done && done(); }, 250);
      }
    }, 55);
  }
  const verdictHTML = v => `<span class="verdict verdict-${v}">Answer: ${v}</span>`;
  window.Demo = { PROMPT, EX, stream, verdictHTML };
})();

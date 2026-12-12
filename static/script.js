document.addEventListener("DOMContentLoaded", function () {
  const words = ["sentiment", "insights", "trends", "data"];
  let wordIndex = 0;
  let charIndex = 0;
  let isDeleting = false;

  const el = document.getElementById("word");

  function typeEffect() {
    const currentWord = words[wordIndex];

    if (isDeleting) {
      charIndex--;
    } else {
      charIndex++;
    }

    el.textContent = currentWord.substring(0, charIndex);

    let speed = isDeleting ? 50 : 100;

    // word fully typed
    if (!isDeleting && charIndex === currentWord.length) {
      speed = 1200; // pause before deleting
      isDeleting = true;
    }
    // word fully deleted
    else if (isDeleting && charIndex === 0) {
      isDeleting = false;
      wordIndex = (wordIndex + 1) % words.length; // 🔁 loop
      speed = 300;
    }

    setTimeout(typeEffect, speed);
  }

  typeEffect();
});

const players = [...document.querySelectorAll("[data-player]")];

for (const player of players) {
  const audio = player.querySelector("audio");
  const controls = player.querySelector(".player");
  const button = player.querySelector(".play");
  const seek = player.querySelector("input");
  const clock = player.querySelector(".clock");
  const error = player.querySelector(".audio-error");

  audio.hidden = true;
  controls.hidden = false;

  button.addEventListener("click", async () => {
    if (!audio.paused) {
      audio.pause();
      return;
    }
    error.hidden = true;
    try {
      await audio.play();
    } catch {
      error.hidden = false;
    }
  });

  const updateState = () => {
    button.classList.toggle("is-playing", !audio.paused);
    button.setAttribute("aria-label", `${audio.paused ? "Play" : "Pause"} clip ${button.dataset.slot}`);
  };

  audio.addEventListener("play", () => {
    for (const other of players) {
      if (other !== player) other.querySelector("audio").pause();
    }
    updateState();
  });
  audio.addEventListener("pause", updateState);
  audio.addEventListener("ended", updateState);
  audio.addEventListener("error", () => { error.hidden = false; });
  audio.addEventListener("timeupdate", () => {
    seek.value = audio.currentTime;
    clock.textContent = `${audio.currentTime.toFixed(1)} s`;
  });
  seek.addEventListener("input", () => {
    audio.currentTime = Number(seek.value);
  });
}

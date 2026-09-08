(() => {
  const heroVideo = document.querySelector('.project-hero-video');

  if (heroVideo) {
    const reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
    const syncHeroVideo = () => {
      if (document.hidden || reducedMotionQuery.matches) {
        heroVideo.pause();
      } else {
        heroVideo.play().catch(() => {});
      }
    };

    reducedMotionQuery.addEventListener('change', syncHeroVideo);
    document.addEventListener('visibilitychange', syncHeroVideo);
    syncHeroVideo();
  }

  const carousels = document.querySelectorAll('.rollout-carousel');

  carousels.forEach((carousel) => {
    const viewport = carousel.querySelector('.rollout-viewport');
    const track = carousel.querySelector('.rollout-strip');
    const cards = Array.from(carousel.querySelectorAll('.rollout-card'));
    const previousButton = carousel.querySelector('.carousel-button-previous');
    const nextButton = carousel.querySelector('.carousel-button-next');
    const dotsContainer = carousel.querySelector('.carousel-dots');
    const count = carousel.querySelector('.carousel-count');
    const mobileQuery = window.matchMedia('(max-width: 768px)');
    let position = 0;
    let touchStartX = null;

    const visibleCards = () => mobileQuery.matches ? 1 : 2;
    const maximumPosition = () => Math.max(0, cards.length - visibleCards());

    function positionLabel(index) {
      const first = index + 1;
      const last = Math.min(cards.length, index + visibleCards());
      return first === last ? `${first} / ${cards.length}` : `${first}–${last} / ${cards.length}`;
    }

    function rebuildDots() {
      dotsContainer.replaceChildren();

      for (let index = 0; index <= maximumPosition(); index += 1) {
        const dot = document.createElement('button');
        dot.className = 'carousel-dot';
        dot.type = 'button';
        dot.setAttribute('aria-label', `Show results ${positionLabel(index)}`);
        dot.addEventListener('click', () => goTo(index));
        dotsContainer.appendChild(dot);
      }
    }

    function syncVideos() {
      const visible = visibleCards();

      cards.forEach((card, index) => {
        const isVisible = index >= position && index < position + visible;
        const video = card.querySelector('video');
        card.setAttribute('aria-hidden', String(!isVisible));
        video.tabIndex = isVisible ? 0 : -1;

        if (isVisible && !document.hidden) {
          video.play().catch(() => {});
        } else {
          video.pause();
        }
      });
    }

    function render() {
      const cardWidth = cards[0].getBoundingClientRect().width;
      const gap = Number.parseFloat(getComputedStyle(track).columnGap) || 0;
      track.style.transform = `translateX(-${position * (cardWidth + gap)}px)`;

      count.textContent = positionLabel(position);

      Array.from(dotsContainer.children).forEach((dot, index) => {
        dot.setAttribute('aria-current', String(index === position));
      });

      syncVideos();
    }

    function goTo(nextPosition) {
      const positionCount = maximumPosition() + 1;
      position = ((nextPosition % positionCount) + positionCount) % positionCount;
      render();
    }

    previousButton.addEventListener('click', () => goTo(position - 1));
    nextButton.addEventListener('click', () => goTo(position + 1));

    viewport.addEventListener('keydown', (event) => {
      if (event.target !== viewport) {
        return;
      }

      if (event.key === 'ArrowLeft') {
        event.preventDefault();
        goTo(position - 1);
      } else if (event.key === 'ArrowRight') {
        event.preventDefault();
        goTo(position + 1);
      }
    });

    viewport.addEventListener('touchstart', (event) => {
      touchStartX = event.changedTouches[0].clientX;
    }, { passive: true });

    viewport.addEventListener('touchend', (event) => {
      if (touchStartX === null) {
        return;
      }

      const distance = event.changedTouches[0].clientX - touchStartX;
      touchStartX = null;

      if (Math.abs(distance) < 45) {
        return;
      }

      goTo(position + (distance < 0 ? 1 : -1));
    }, { passive: true });

    window.addEventListener('resize', render);
    mobileQuery.addEventListener('change', () => {
      position = Math.min(position, maximumPosition());
      rebuildDots();
      render();
    });
    document.addEventListener('visibilitychange', syncVideos);

    rebuildDots();
    render();
  });
})();

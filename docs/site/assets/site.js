/* Paramend documentation — progressive enhancement.
   No framework, no network requests. All content and navigation work with this
   file disabled. */
(function () {
  'use strict';

  var root = document.documentElement;
  root.classList.add('has-js');

  /* Reading progress ------------------------------------------------------ */
  var progress = document.querySelector('.progress-value');
  if (progress) {
    var updateProgress = function () {
      var doc = document.documentElement;
      var max = doc.scrollHeight - window.innerHeight;
      var ratio = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
      progress.style.transform = 'scaleX(' + ratio.toFixed(4) + ')';
    };
    var progressTick = false;
    window.addEventListener('scroll', function () {
      if (!progressTick) {
        progressTick = true;
        window.requestAnimationFrame(function () {
          progressTick = false;
          updateProgress();
        });
      }
    }, { passive: true });
    window.addEventListener('resize', updateProgress, { passive: true });
    updateProgress();
  }

  /* Copy buttons on code blocks ------------------------------------------ */
  function legacyCopy(text) {
    var area = document.createElement('textarea');
    area.value = text;
    area.setAttribute('readonly', '');
    area.style.position = 'fixed';
    area.style.top = '-1000px';
    document.body.appendChild(area);
    area.select();
    var ok = false;
    try {
      ok = document.execCommand('copy');
    } catch (error) {
      ok = false;
    }
    document.body.removeChild(area);
    return ok;
  }

  function addCopyButton(pre) {
    if (pre.closest('.code-shell') && pre.closest('.code-shell').querySelector('.copy-button')) {
      return;
    }
    var shell = document.createElement('div');
    shell.className = 'code-shell';
    pre.parentNode.insertBefore(shell, pre);
    shell.appendChild(pre);

    var button = document.createElement('button');
    button.type = 'button';
    button.className = 'copy-button';
    button.textContent = 'Copy';
    button.setAttribute('aria-label', 'Copy code block');
    var resetTimer = null;
    button.addEventListener('click', function () {
      var code = pre.querySelector('code');
      var text = code ? code.textContent : pre.textContent;
      var done = false;
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(text).then(function () {
          flash('Copied');
        }, function () {
          flash(legacyCopy(text) ? 'Copied' : 'Select and copy');
        });
      } else {
        done = legacyCopy(text);
        flash(done ? 'Copied' : 'Select and copy');
      }
    });
    function flash(label) {
      if (resetTimer) {
        window.clearTimeout(resetTimer);
      }
      button.textContent = label;
      resetTimer = window.setTimeout(function () {
        button.textContent = 'Copy';
      }, 1800);
    }
    shell.appendChild(button);
  }

  var codeBlocks = document.querySelectorAll('main pre');
  for (var c = 0; c < codeBlocks.length; c += 1) {
    addCopyButton(codeBlocks[c]);
  }

  /* Active section in the table of contents ------------------------------- */
  var tocLinks = document.querySelectorAll('.toc-list a[href^="#"]');
  if (tocLinks.length && 'IntersectionObserver' in window) {
    var linkById = {};
    for (var t = 0; t < tocLinks.length; t += 1) {
      linkById[tocLinks[t].getAttribute('href').slice(1)] = tocLinks[t];
    }
    var setActive = function (id) {
      for (var i = 0; i < tocLinks.length; i += 1) {
        if (tocLinks[i] === linkById[id]) {
          tocLinks[i].classList.add('is-active');
          tocLinks[i].setAttribute('aria-current', 'location');
        } else {
          tocLinks[i].classList.remove('is-active');
          tocLinks[i].removeAttribute('aria-current');
        }
      }
    };
    var headingWatch = new IntersectionObserver(function (entries) {
      for (var i = 0; i < entries.length; i += 1) {
        if (entries[i].isIntersecting && entries[i].target.id in linkById) {
          setActive(entries[i].target.id);
        }
      }
    }, { rootMargin: '-12% 0px -74% 0px', threshold: 0 });
    for (var h = 0; h < tocLinks.length; h += 1) {
      var heading = document.getElementById(tocLinks[h].getAttribute('href').slice(1));
      if (heading) {
        headingWatch.observe(heading);
      }
    }
  }
})();

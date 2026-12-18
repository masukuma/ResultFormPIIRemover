// The library's browse pages: a filter applies as soon as it is chosen
// (without this script, its Apply button does), and leaves out of the
// address the values that are the defaults.
(function () {
  "use strict";
  var form = document.querySelector("form.filters");
  if (!form) return;
  var button = form.querySelector("button[type=submit]");
  if (button) button.hidden = true;
  function go() {
    var parts = [];
    var selects = form.querySelectorAll("select");
    for (var i = 0; i < selects.length; i++) {
      var s = selects[i];
      if (s.value !== (s.getAttribute("data-default") || "")) {
        parts.push(encodeURIComponent(s.name) + "=" + encodeURIComponent(s.value));
      }
    }
    window.location.href = form.getAttribute("action") + (parts.length ? "?" + parts.join("&") : "");
  }
  form.addEventListener("change", go);
  form.addEventListener("submit", function (ev) {
    ev.preventDefault();
    go();
  });
})();

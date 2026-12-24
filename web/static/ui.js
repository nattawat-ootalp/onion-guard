// Keeps a page's filters in the address bar, so a filtered list survives a
// reload and can be sent to a colleague. `fields` maps a query name to its
// control; `apply` redraws the list. Returns a function that clears them all.
// The public site carries the same function in web-static/common.js.
function bindFilters(fields, apply) {
  var names = Object.keys(fields);
  var initial = {};
  var params = new URLSearchParams(location.search);

  function changed() {
    var next = new URLSearchParams(location.search);
    names.forEach(function (n) {
      if (fields[n].value === initial[n]) next.delete(n);
      else next.set(n, fields[n].value);
    });
    var query = next.toString();
    history.replaceState(null, '', location.pathname + (query ? '?' + query : ''));
    apply();
  }

  names.forEach(function (n) {
    var el = fields[n];
    initial[n] = el.value;
    if (params.has(n)) {
      el.value = params.get(n);
      // An option that no longer exists leaves a select blank; fall back.
      if (el.tagName === 'SELECT' && el.selectedIndex < 0) el.value = initial[n];
    }
    el.addEventListener('input', changed);
  });
  apply();

  return function reset() {
    names.forEach(function (n) { fields[n].value = initial[n]; });
    changed();
  };
}

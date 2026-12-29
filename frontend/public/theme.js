// Set theme before first paint to prevent flash. A file of its own, because the
// security policy (nginx.conf) blocks scripts written inside the page.
document.documentElement.setAttribute("data-theme", localStorage.getItem("theme") || "dark");

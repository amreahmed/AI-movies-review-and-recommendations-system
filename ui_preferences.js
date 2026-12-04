(() => {
    const interfaceState = document.querySelector("#film-interface");
    if (!interfaceState) return;

    const root = document.documentElement;
    const { lang, theme, screen } = interfaceState.dataset;
    const url = new URL(window.location.href);
    const storageKey = "film-catalogue.theme";
    const validTheme = (value) => value === "dark" || value === "light";

    try {
        const remembered = localStorage.getItem(storageKey);
        if (!root.dataset.filmTheme && !validTheme(url.searchParams.get("theme")) &&
            validTheme(remembered) && remembered !== theme) {
            url.searchParams.set("theme", remembered);
            window.location.replace(url.href);
            return;
        }
        localStorage.setItem(storageKey, theme);
    } catch {
        // The URL still carries preferences when browser storage is unavailable.
    }

    root.lang = lang;
    root.dir = lang === "ar" ? "rtl" : "ltr";
    root.dataset.filmTheme = theme;
    root.style.colorScheme = theme;

    const previousScreen = root.dataset.filmScreen;
    root.dataset.filmScreen = screen;
    if (previousScreen && previousScreen !== screen) {
        const paginating = previousScreen.startsWith("discover-") && screen.startsWith("discover-");
        requestAnimationFrame(() => {
            const results = document.querySelector(".discover-heading");
            if (paginating && results) {
                results.scrollIntoView({ block: "start" });
            } else {
                document.querySelector('[data-testid="stMain"]')?.scrollTo(0, 0);
                window.scrollTo(0, 0);
            }
        });
        if (previousScreen.startsWith("personal-") && /^personal-(films|genres|results)$/.test(screen)) {
            const headingId = screen.replace("personal-", "personal-heading-");
            const focusStep = () => {
                if (root.dataset.filmScreen !== screen) {
                    stepObserver.disconnect();
                    return;
                }
                const heading = document.getElementById(headingId);
                if (!heading) return;
                stepObserver.disconnect();
                requestAnimationFrame(() => {
                    if (heading.isConnected && root.dataset.filmScreen === screen) heading.focus({ preventScroll: true });
                });
            };
            const stepObserver = new MutationObserver(focusStep);
            stepObserver.observe(document.body, { childList: true, subtree: true });
            setTimeout(() => stepObserver.disconnect(), 12000);
            focusStep();
        }
    }

    if (!window.filmDirectionObserver) {
        const applyDirections = () => {
            const fields = document.querySelectorAll('[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea');
            for (const field of fields) field.dir = "auto";
        };
        window.filmDirectionObserver = new MutationObserver(applyDirections);
        window.filmDirectionObserver.observe(document.body, { childList: true, subtree: true });
        applyDirections();
    }
})();

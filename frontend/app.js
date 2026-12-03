const h = React.createElement;
const { useState, useEffect, useRef } = React;

const getJSON = (url) =>
  fetch(url).then((r) => {
    if (!r.ok) throw new Error(r.status);
    return r.json();
  });

const posterCache = {};

function PosterBox({ movie, big }) {
  const [url, setUrl] = useState(posterCache[movie.id] || null);
  useEffect(() => {
    let alive = true;
    if (posterCache[movie.id] !== undefined) {
      setUrl(posterCache[movie.id]);
      return undefined;
    }
    getJSON("/api/poster/" + movie.id)
      .then((d) => {
        posterCache[movie.id] = d.url;
        if (alive) setUrl(d.url);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [movie.id]);
  const hue = (movie.id * 47) % 360;
  const style = url
    ? { backgroundImage: "url(" + url + ")" }
    : {
        background:
          "linear-gradient(160deg, hsl(" + hue + " 55% 34%), hsl(" + ((hue + 50) % 360) + " 60% 12%))",
      };
  return h(
    "div",
    { className: "poster" + (big ? " big" : ""), style: style },
    !url && h("span", { className: "poster-title" }, movie.name)
  );
}

function Card({ movie, onOpen }) {
  const meta = [movie.year, movie.genres.slice(0, 2).join(" · ")].filter(Boolean).join(" · ");
  return h(
    "div",
    { className: "card", onClick: () => onOpen(movie) },
    h(PosterBox, { movie: movie }),
    movie.rating ? h("span", { className: "badge" }, "★ " + movie.rating) : null,
    h(
      "div",
      { className: "card-info" },
      h("div", { className: "card-name" }, movie.name),
      h("div", { className: "card-meta" }, meta)
    )
  );
}

function Row({ title, items, onOpen }) {
  const ref = useRef(null);
  const scroll = (dir) => ref.current && ref.current.scrollBy({ left: dir * 640, behavior: "smooth" });
  if (!items || !items.length) return null;
  return h(
    "section",
    { className: "row" },
    h("h2", null, title),
    h(
      "div",
      { className: "row-wrap" },
      h("button", { className: "arrow left", onClick: () => scroll(-1) }, "‹"),
      h(
        "div",
        { className: "scroller", ref: ref },
        items.map((m) => h(Card, { key: m.id, movie: m, onOpen: onOpen }))
      ),
      h("button", { className: "arrow right", onClick: () => scroll(1) }, "›")
    )
  );
}

function Modal({ movie, onClose, onOpen }) {
  const [more, setMore] = useState([]);
  useEffect(() => {
    setMore([]);
    getJSON("/api/similar?ids=" + movie.id + "&n=12")
      .then(setMore)
      .catch(() => {});
  }, [movie.id]);
  useEffect(() => {
    const onKey = (e) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  return h(
    "div",
    { className: "overlay", onClick: onClose },
    h(
      "div",
      { className: "modal", onClick: (e) => e.stopPropagation() },
      h("button", { className: "close", onClick: onClose }, "×"),
      h(
        "div",
        { className: "modal-top" },
        h(PosterBox, { movie: movie, big: true }),
        h(
          "div",
          null,
          h("h1", null, movie.name),
          h("p", { className: "muted" }, movie.year || ""),
          h(
            "div",
            { className: "chips" },
            movie.genres.map((g) => h("span", { key: g, className: "chip" }, g))
          ),
          movie.rating ? h("p", null, "You rated this ", h("b", null, movie.rating + "★")) : null
        )
      ),
      h("h3", null, "More like this"),
      h(
        "div",
        { className: "grid" },
        more.map((m) => h(Card, { key: m.id, movie: m, onOpen: onOpen }))
      )
    )
  );
}

function UserView({ onOpen }) {
  const [meta, setMeta] = useState(null);
  const [uid, setUid] = useState("1");
  const [data, setData] = useState(null);
  const [err, setErr] = useState("");

  const load = (id) => {
    setErr("");
    getJSON("/api/user/" + id)
      .then(setData)
      .catch(() => {
        setData(null);
        setErr("No user with that ID.");
      });
  };
  useEffect(() => {
    getJSON("/api/meta").then(setMeta).catch(() => {});
    load(1);
  }, []);
  const surprise = () => {
    if (!meta) return;
    const lo = meta.users[0];
    const hi = meta.users[1];
    const id = lo + Math.floor(Math.random() * (hi - lo + 1));
    setUid(String(id));
    load(id);
  };

  return h(
    "div",
    null,
    h(
      "div",
      { className: "controls" },
      h("label", null, "User ID"),
      h("input", {
        type: "number",
        value: uid,
        onChange: (e) => setUid(e.target.value),
        onKeyDown: (e) => {
          if (e.key === "Enter") load(uid);
        },
      }),
      h("button", { onClick: () => load(uid) }, "Show"),
      h("button", { className: "ghost", onClick: surprise }, "Surprise me")
    ),
    err ? h("p", { className: "error" }, err) : null,
    data
      ? h(
          "div",
          null,
          h(Row, { title: "Recently liked by user " + data.user_id, items: data.liked, onOpen: onOpen }),
          data.rows.map((r) => h(Row, { key: r.title, title: r.title, items: r.items, onOpen: onOpen }))
        )
      : null
  );
}

function TasteView({ onOpen }) {
  const [q, setQ] = useState("");
  const [results, setResults] = useState([]);
  const [picked, setPicked] = useState([]);
  const [recs, setRecs] = useState([]);

  useEffect(() => {
    if (q.trim().length < 2) {
      setResults([]);
      return undefined;
    }
    const t = setTimeout(() => {
      getJSON("/api/search?q=" + encodeURIComponent(q))
        .then(setResults)
        .catch(() => {});
    }, 250);
    return () => clearTimeout(t);
  }, [q]);

  useEffect(() => {
    if (!picked.length) {
      getJSON("/api/trending")
        .then((d) => setRecs(d.rows[0].items))
        .catch(() => {});
      return;
    }
    getJSON("/api/similar?ids=" + picked.map((m) => m.id).join(",") + "&n=30")
      .then(setRecs)
      .catch(() => {});
  }, [picked]);

  const add = (m) => {
    if (!picked.find((p) => p.id === m.id)) setPicked(picked.concat([m]));
    setQ("");
    setResults([]);
  };
  const remove = (id) => setPicked(picked.filter((p) => p.id !== id));

  return h(
    "div",
    null,
    h(
      "div",
      { className: "controls" },
      h(
        "div",
        { className: "search" },
        h("input", {
          placeholder: "Search a movie you like…",
          value: q,
          onChange: (e) => setQ(e.target.value),
        }),
        results.length
          ? h(
              "div",
              { className: "dropdown" },
              results.map((m) =>
                h("div", { key: m.id, onClick: () => add(m) }, m.name + (m.year ? " (" + m.year + ")" : ""))
              )
            )
          : null
      )
    ),
    h(
      "div",
      { className: "picked" },
      picked.map((m) => h("span", { key: m.id, className: "pick", onClick: () => remove(m.id) }, m.name + "  ×"))
    ),
    h(Row, {
      title: picked.length ? "Because you picked " + picked.map((m) => m.name).join(", ") : "Popular right now",
      items: recs,
      onOpen: onOpen,
    })
  );
}

function App() {
  const [tab, setTab] = useState("user");
  const [open, setOpen] = useState(null);
  const tabBtn = (id, label) =>
    h("button", { className: tab === id ? "active" : "", onClick: () => setTab(id) }, label);
  return h(
    "div",
    null,
    h(
      "header",
      null,
      h("div", { className: "logo" }, "CINE", h("span", null, "MATCH")),
      h("nav", null, tabBtn("user", "Existing user"), tabBtn("taste", "Build your taste"))
    ),
    h("main", null, tab === "user" ? h(UserView, { onOpen: setOpen }) : h(TasteView, { onOpen: setOpen })),
    h(
      "footer",
      { className: "foot" },
      "This product uses the TMDB API but is not endorsed or certified by TMDB. ",
      "Ratings data: MovieLens 1M (GroupLens Research)."
    ),
    open ? h(Modal, { movie: open, onClose: () => setOpen(null), onOpen: setOpen }) : null
  );
}

ReactDOM.createRoot(document.getElementById("root")).render(h(App));

"""Campus Lost & Found: a small Streamlit app.

    python db.py            # once: create the database from data/reports.csv
    streamlit run app.py

Pages (sidebar):
    Find my item    anyone: describe what you lost, see the closest found items
    Log an item     staff: record an item that was lost or handed in as found
    Browse          staff: list everything logged; tick items off (lost -> found, found -> returned)
"""
from datetime import date
from pathlib import Path

import streamlit as st

import db
from src.inference import forward_chain, initialize_working_memory
from src.loader import load_rules, load_stopwords
from src.models import Report
from src.ranker import rank_candidates

DATA = Path(__file__).parent / "data"
RULES = load_rules(str(DATA / "rules.json"))
STOPWORDS = load_stopwords(str(DATA / "stopwords.txt"))

MIN_SCORE = 0.15                 # hide very weak matches; set to 0 to show everything
NO_DATE = date(1970, 1, 1)       # "not sure when": an early date, so the date rule rules nothing out
ID_NOTE = "For student IDs, passports and bank cards, please also tell campus security."

db.init_db()
if not db.load_reports()[0]:                  # empty database (fresh start or hosting): seed it
    db.import_csv(DATA / "reports.csv")

st.set_page_config(page_title="Campus Lost & Found", layout="centered")

if "flash" in st.session_state:               # message that survives a rerun
    st.success(st.session_state.pop("flash"))


# ------------------------------------------------------------ helpers
def nice(value: str) -> str:
    """'unknown' reads as 'Not sure'; 'csm_building' reads as 'csm building'."""
    return "Not sure" if value == db.UNKNOWN else value.replace("_", " ")


def process(report):
    """Run the pipeline's symbolic stage. An unknown zone adds no zone fact, so
    'not sure where' neither matches nor mismatches any place."""
    proc = initialize_working_memory(report, STOPWORDS)
    if report.zone == db.UNKNOWN:
        proc.facts.discard(("zone", db.UNKNOWN))
    return forward_chain(proc, RULES)


def matches_on(mine, other) -> str:
    """Plain-English list of what the two reports have in common."""
    parts = []
    for pred, value in sorted(mine.facts & other.facts):
        if pred == "token":
            continue
        parts.append(f"same place ({nice(value)})" if pred == "zone" else value.replace("_", " ").lower())
    return ", ".join(parts) or "similar wording"


# ----------------------------------------------------------- page: find
def page_find() -> None:
    st.header("Find my item")
    st.write("Describe what you lost. We'll show the closest items that have been turned in.")

    text = st.text_area("What did you lose?", key="find_text",
                        placeholder="e.g. matte black hydro flask with stickers")
    cats, zones = db.categories(), db.zones()
    c1, c2 = st.columns(2)
    domain = c1.selectbox("Type of item", cats, index=cats.index(db.UNKNOWN),
                          format_func=nice, key="find_cat")
    zone = c2.selectbox("Where did you lose it?", zones, index=zones.index(db.UNKNOWN),
                        format_func=nice, key="find_zone")
    if domain == "ids":
        st.info(ID_NOTE)
    knows_date = st.checkbox("I remember roughly when I lost it", key="find_knows")
    lost_on = st.date_input("Date lost", value=date.today(), key="find_date") if knows_date else NO_DATE

    if not st.button("Find my item", key="find_go"):
        return
    if not text.strip():
        st.error("Please describe your item first.")
        return

    returned = db.resolved_ids()
    found = [r for r in db.load_reports()[1] if r.id not in returned]   # returned items are gone
    if not found:
        st.info("No found items are waiting to be claimed right now.")
        return
    mine = process(Report(id="QUERY", domain=domain, date=lost_on, zone=zone, text=text.strip()))
    pool = [process(r) for r in found]
    by_id = {p.report.id: p for p in pool}
    ranking = [(fid, s) for fid, s in rank_candidates(mine, pool)
               if s > 0 and s >= MIN_SCORE][:3]

    if not ranking:
        st.warning("Nothing close has been turned in yet. Try adding more detail, or check "
                   "again later.")
        return
    st.subheader("Closest items turned in")
    for n, (fid, _score) in enumerate(ranking, start=1):
        other = by_id[fid]
        r = other.report
        with st.container(border=True):
            st.markdown(f"**{n}. {r.text}**")
            st.caption(f"Found {r.date} near {nice(r.zone)} | {nice(r.domain)}")
            st.write("Matches on: " + matches_on(mine, other))
    st.caption("Bring a photo or a detail only the owner would know when you go to claim it.")


# ------------------------------------------------------------- page: log
def page_log() -> None:
    st.header("Log an item")
    st.caption("For staff: record an item that was reported lost or handed in as found.")

    with st.form("log", clear_on_submit=True):
        role = st.radio("This item was", ["found", "lost"], horizontal=True, key="log_role",
                        format_func=lambda r: "Handed in (found)" if r == "found" else "Reported lost")
        text = st.text_area("Describe the item", key="log_text",
                            placeholder="e.g. matte black hydro flask, stickers on the side")
        c1, c2, c3 = st.columns(3)
        domain = c1.selectbox("Type of item", db.categories(), format_func=nice, key="log_cat")
        when = c2.date_input("Date", value=date.today(), key="log_date")
        zone = c3.selectbox("Place", db.zones(), format_func=nice, key="log_zone")
        st.caption("Not sure of the place or type? Choose 'Not sure'. Put details like "
                   "'under a table near the vending machine' in the description.")
        if st.form_submit_button("Save"):
            try:
                new_id = db.add_report(role, domain, when.isoformat(), zone, text)
                st.success(f"Saved as {new_id}.")
                if domain == "ids":
                    st.info(ID_NOTE)
            except ValueError as err:
                st.error(str(err))

    with st.expander("Add a new place or type of item"):
        new_zone = st.text_input("New place", key="new_zone")
        new_cat = st.text_input("New type of item", key="new_cat")
        if st.button("Add", key="add_lists"):
            try:
                added = []
                if new_zone.strip():
                    added.append(f"place '{db.add_zone(new_zone)}'")
                if new_cat.strip():
                    added.append(f"type '{db.add_category(new_cat)}'")
                if not added:
                    raise ValueError("type a new place or type of item first")
            except ValueError as err:
                st.error(str(err))
            else:
                st.session_state["flash"] = "Added " + " and ".join(added) + "."
                st.rerun()
        st.caption("New types have no rules yet, so they match by shared words only.")


# ----------------------------------------------------------- page: browse
def page_browse() -> None:
    st.header("Browse")
    st.caption("Tick the box to check an item off. Returned items stop showing up in "
               "'Find my item'.")
    lost, found = db.load_reports()
    done = db.resolved_ids()

    kind = st.radio("Show", ["Lost", "Found"], horizontal=True, key="browse_kind")
    reports = lost if kind == "Lost" else found
    word = "Found" if kind == "Lost" else "Returned"     # what ticking the box means
    status = st.radio("Status", [f"Not {word.lower()} yet", word, "Everything"],
                      horizontal=True, key=f"browse_status_{kind}")
    query = st.text_input("Search", key="browse_q", placeholder="e.g. black, library")

    n_done = sum(r.id in done for r in reports)
    st.caption(f"{len(reports)} {kind.lower()} report(s): {n_done} {word.lower()}, "
               f"{len(reports) - n_done} still open")

    terms = query.lower().split()
    shown = [r for r in reports
             if all(t in f"{r.text} {r.zone} {r.domain}".lower() for t in terms)
             and (status == "Everything" or (r.id in done) == (status == word))]
    if not shown:
        st.info("Nothing to show.")
        return

    head = st.columns([5, 2, 2, 1])
    for col, title in zip(head, ["Item", "Place", "Date", word]):
        col.markdown(f"**{title}**")
    for r in shown:
        row = st.columns([5, 2, 2, 1])
        row[0].write(r.text)
        row[0].caption(r.id)
        row[1].write(nice(r.zone))
        row[2].write(str(r.date))
        ticked = row[3].checkbox(word, value=r.id in done, key=f"done_{r.id}",
                                 label_visibility="collapsed")
        if ticked != (r.id in done):                    
            db.set_resolved(r.id, ticked)
            st.rerun()


# --------------------------------------------------------------- sidebar
st.sidebar.title("Campus Lost & Found")
page = st.sidebar.radio("Menu", ["Find my item", "Log an item", "Browse"], key="page")
{"Find my item": page_find, "Log an item": page_log, "Browse": page_browse}[page]()

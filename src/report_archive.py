"""Report archive entry merging and selected-only rendering."""
def merge_report_entries(published, runtime):
    # Keep existing runtime precedence for duplicate dates, while retaining the
    # published archive (including reconstructed reports) beyond runtime's limit.
    by_date = {entry["date"]: entry for entry in [*published, *runtime]
               if isinstance(entry, dict) and entry.get("date")}
    return [by_date[k] for k in sorted(by_date, reverse=True)]


def render_older_reports(st, entries, *, base_url, cache_key, loader, universe):
    by_date = {entry["date"]: entry for entry in entries if entry.get("date") and entry.get("md")}
    if not by_date:
        return
    st.markdown("#### Recent archive")
    chosen = st.selectbox("Archived report", list(by_date), index=None,
                          placeholder="Choose a report date", key=f"archived_report_{universe}")
    if chosen is None:
        return
    try:
        markdown = loader(f"{base_url}/{by_date[chosen]['md']}", cache_key=cache_key)
        st.markdown(markdown)
    except Exception:
        st.caption("Could not load this report.")

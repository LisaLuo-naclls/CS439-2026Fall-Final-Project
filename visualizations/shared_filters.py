"""
Borough and cuisine filters shared by every tab.

Place this file in the visualizations/ folder. main.py does not need to change:
each tab imports this module and talks to it.

How it works
  * There is ONE shared state:  filters.borough  and  filters.cuisine
    (None means "all boroughs" / "all cuisines").
  * When the user changes a filter in a tab, that tab calls
        filters.set(borough=..., cuisine=..., source=token)
  * Every other tab hears about it. A tab that is on screen updates right away;
    a tab that is hidden remembers the change and updates the moment it is
    shown, so switching tabs never costs a redraw you cannot see.
  * `source` is a private token each tab passes, so a tab ignores its own
    changes and nothing can loop.

How to hook up a tab (3 steps)
    token = object()
    # 1. when the USER changes a filter:
    filters.set(borough=None or "Brooklyn", cuisine=None or "Korean", source=token)
    # 2. a function that copies filters.borough / filters.cuisine into the tab's
    #    own controls and redraws (it must NOT call filters.set):
    def apply_shared(): ...
    # 3. connect it:
    link(frame, apply_shared, token)
Also read filters.borough / filters.cuisine once when the tab is built.
"""

import traceback
import tkinter as tk

_UNSET = object()


class SharedFilters:
    def __init__(self):
        self.borough = None   # None = all boroughs, otherwise e.g. "Brooklyn"
        self.cuisine = None   # None = all cuisines, otherwise e.g. "Korean"
        self._listeners = []

    def set(self, borough=_UNSET, cuisine=_UNSET, source=None):
        """Change one or both filters. Listeners are told only if something changed."""
        changed = []
        if borough is not _UNSET and borough != self.borough:
            self.borough = borough
            changed.append("borough")
        if cuisine is not _UNSET and cuisine != self.cuisine:
            self.cuisine = cuisine
            changed.append("cuisine")
        if not changed:
            return
        for listener in list(self._listeners):
            try:
                listener(changed, source)
            except tk.TclError:           # that tab's widgets were destroyed
                self.unsubscribe(listener)
            except Exception:             # one tab's bug must not stop the others
                traceback.print_exc()

    def subscribe(self, listener):
        if listener not in self._listeners:
            self._listeners.append(listener)

    def unsubscribe(self, listener):
        if listener in self._listeners:
            self._listeners.remove(listener)


filters = SharedFilters()


def link(widget, apply, token):
    """
    Keep a tab in step with the shared filters.

    widget : the tab's main widget (used to tell whether the tab is on screen)
    apply  : function that reads `filters` and updates the tab (must not publish)
    token  : the same object the tab passes as `source=` when it publishes
    """
    pending = {"stale": False}

    def run():
        pending["stale"] = False
        apply()

    def on_change(_changed, source):
        if source is token:
            return                      # this tab made the change itself
        if widget.winfo_ismapped():
            run()                       # visible: update now
        else:
            pending["stale"] = True     # hidden: update when it is shown

    def on_map(event):
        if event.widget is widget and pending["stale"]:
            run()

    def on_destroy(event):
        if event.widget is widget:
            filters.unsubscribe(on_change)

    filters.subscribe(on_change)
    widget.bind("<Map>", on_map, add="+")
    widget.bind("<Destroy>", on_destroy, add="+")

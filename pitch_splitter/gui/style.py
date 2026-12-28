"""What the window looks like."""

# Colors of the note map, for light and dark windows. Blue is for slices only,
# and paler for those that are filled in.
LIGHT = {"surface": "#ffffff", "shade": "#f5f5f5", "grid": "#e7e7e7", "axis": "#c2c2c2",
         "dim": "#666666", "ink": "#191919", "slice": "#257de0", "rest": "#a8a8a8",
         "muted": "#cccccc", "glow": "#dcebfb", "filled": "#8fbdf0", "ignored": "#ececec"}
DARK = {"surface": "#191919", "shade": "#212121", "grid": "#303030", "axis": "#474747",
        "dim": "#9c9c9c", "ink": "#efefef", "slice": "#338ced", "rest": "#666666",
        "muted": "#404040", "glow": "#1d3450", "filled": "#275a92", "ignored": "#262626"}


def tick_boxes(parent, outline: str = "#8a8a8a", fill: str = LIGHT["slice"]) -> dict:
    """Pictures of a tick box, by whether it's ticked. Tk forgets them unless someone
    keeps them."""
    import tkinter as tk
    boxes = {ticked: tk.PhotoImage(master=parent, width=13, height=13) for ticked in (False, True)}
    for side in ((0, 0, 13, 1), (0, 12, 13, 13), (0, 0, 1, 13), (12, 0, 13, 13)):
        boxes[False].put(outline, to=side)
    boxes[True].put(fill, to=(0, 0, 13, 13))
    for x, y in ((3, 6), (4, 7), (5, 8), (6, 7), (7, 6), (8, 5), (9, 4)):
        boxes[True].put("#ffffff", to=(x, y - 1, x + 1, y + 1))
    return boxes


def set_style(root) -> tuple[dict, dict]:
    """Windows and macOS have a look of their own. On Linux, replace Tk's gray one.
    Returns tick_boxes(), the usual ones and gray ones."""
    from tkinter import font, ttk
    style = ttk.Style(root)
    edge = "#c9c9c9"
    boxes, gray_boxes = tick_boxes(root), tick_boxes(root, edge, edge)
    if style.theme_use() == "default":
        style.theme_use("clam")
        plain, ink, blue = "#f4f4f4", LIGHT["ink"], LIGHT["slice"]
        root.configure(background=plain)
        style.configure(".", background=plain, foreground=ink, bordercolor=edge,
                        lightcolor=plain, darkcolor=plain, troughcolor="#dedede",
                        selectbackground=blue, selectforeground="#ffffff",
                        insertcolor=ink, arrowcolor="#555555", gripcount=0)
        style.map(".", background=[("disabled", plain), ("active", "#ffffff")])
        style.configure("TButton", padding=(8, 4))
        style.map("TButton", bordercolor=[("alternate", blue)], background=[
            ("disabled", plain), ("pressed", "#dedede"), ("active", "#ffffff")])
        for kind in ("TEntry", "TSpinbox", "TCombobox"):
            style.map(kind, fieldbackground=[("disabled", plain), ("", "#ffffff")])
        style.configure("TScale", sliderlength=16)
        style.configure("TProgressbar", background=blue)
        style.map("TNotebook.Tab", background=[("!selected", "#e4e4e4")])
        style.map("Treeview", background=[("selected", LIGHT["glow"])],
                  foreground=[("selected", ink)])
        for option, value in (
                ("*Menu.background", "#ffffff"), ("*Menu.activeBackground", LIGHT["glow"]),
                ("*Menu.activeForeground", ink), ("*Menu.activeBorderWidth", 0),
                ("*Menu.relief", "solid"), ("*Listbox.selectBackground", LIGHT["glow"]),
                ("*Listbox.selectForeground", ink), ("*Listbox.background", "#ffffff")):
            root.option_add(option, value)
        style.element_create("tick", "image", boxes[False],
                             ("disabled", "selected", gray_boxes[True]),
                             ("disabled", gray_boxes[False]),
                             ("selected", boxes[True]), width=20, sticky="w")
        style.layout("TCheckbutton", [("Checkbutton.padding", {"sticky": "nswe", "children": [
            ("tick", {"side": "left", "sticky": ""}),
            ("Checkbutton.focus", {"side": "left", "sticky": "w", "children": [
                ("Checkbutton.label", {"sticky": "nswe"})]})]})])
    line = font.nametofont("TkDefaultFont", root).metrics("linespace")
    style.configure("Takes.Treeview", rowheight=line + 6)
    # Its rows have no branches to open, so leave out the space for the arrow.
    style.layout("Takes.Treeview.Item", [("Treeitem.padding", {"sticky": "nswe", "children": [
        ("Treeitem.image", {"side": "left", "sticky": ""}),
        ("Treeitem.text", {"sticky": "nswe"})]})])
    style.configure("Dim.TLabel", foreground="gray")
    style.configure("Bad.TLabel", foreground="#d03b3b")
    gray = style.lookup("TSpinbox", "foreground", ["disabled"]) or "gray"
    style.map("TSpinbox", foreground=[("disabled", gray), ("invalid", "#d03b3b")])
    return boxes, gray_boxes

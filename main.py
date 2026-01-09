import ttkbootstrap as ttk
from gui import App

if __name__ == "__main__":
    root = ttk.Window(themename="flatly")
    try:
        from ctypes import windll

        windll.shcore.SetProcessDpiAwareness(1)
    except:
        pass

    app = App(root)
    root.mainloop()
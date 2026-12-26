"""Desktop reminder window, launched independently of the service."""
import sys
import tkinter as tk
from tkinter import ttk

def main():
    root = tk.Tk()
    root.title("EDITH · Task reminder")
    root.attributes("-topmost", True)
    root.resizable(False, False)
    frame = ttk.Frame(root, padding=20)
    frame.pack(fill="both", expand=True)
    ttk.Label(frame, text="EDITH · Task reminder", font=("Segoe UI", 14, "bold")).pack(anchor="w")
    ttk.Label(frame, text=sys.argv[1] if len(sys.argv)>1 else "Upcoming task", wraplength=360).pack(anchor="w", pady=12)
    ttk.Button(frame, text="Dismiss", command=root.destroy).pack(anchor="e")
    root.after(60000, root.destroy)
    root.mainloop()

if __name__ == "__main__":
    main()

from tkinter import Tk
from app.gui import BONe_DLFit2D

def main():
    root = Tk()
    root.title('BONe Deep Learning Fitting 2D')
    root.geometry('')
    root.minsize(600, 820)
    app = BONe_DLFit2D(root)
    root.mainloop()

if __name__ == '__main__':
    main()
import sqlite3

name = input("Enter child's name: ")
age = input("Enter child's age: ")

conn = sqlite3.connect("therapy_progress.db")
c = conn.cursor()

c.execute("INSERT INTO children (name, age) VALUES (?, ?)", (name, age))

conn.commit()
conn.close()

print("🎉 Child added successfully!")

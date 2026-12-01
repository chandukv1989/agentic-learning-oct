def some_function():
    raise Exception("Something went wrong")

def another_function():
    raise Exception("Something went wrong")    

try:
    a = int(input("Enter a number: "))
    b = 10 / a
except ValueError:
    print("Invalid input")
except ZeroDivisionError:
    try:
        some_function()
        another_function()
    except Exception as e:
        print(f"Caught an exception: {e}")
    print("Cannot divide by zero")
finally:
    print("Finally block executed")


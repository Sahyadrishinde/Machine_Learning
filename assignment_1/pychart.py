#py chart
import matplotlib.pyplot as plt
subject=["python","java","DS"]
marks=[10,20,30]
plt.pie(marks,labels=subject,autopct='%1.1f%%',startangle=90)
plt.title("Student marks")
plt.show()  
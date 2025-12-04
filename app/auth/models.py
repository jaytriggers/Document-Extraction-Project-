from invoice_ie.app.auth.database import Base 
from sqlalchemy import Column, Integer, String 

#inherits the Base instance making it an ORM
class User(Base): 
    __tablename__ = 'users' 
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True)
    hashed_password = Column(String)
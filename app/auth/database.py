from sqlalchemy import create_engine 
from sqlalchemy.orm import sessionmaker 
from sqlalchemy.ext.declarative import declarative_base

SQLALCHEMY_DATABASE_URL =("sqlite:///./users.db")

# creates an engine that connects to the database 
engine = create_engine(SQLALCHEMY_DATABASE_URL , connect_args = {'check_same_thread':False})
# creates sessions that runs tasks
SessionLocal = sessionmaker(autocommit =False , autoflush=False, bind =engine ) 
# creates an instance of the ORM(object relational mapping)
Base = declarative_base()
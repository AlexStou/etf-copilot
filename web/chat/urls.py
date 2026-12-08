from django.urls import path

from . import views

app_name = "chat"

urlpatterns = [
    path("", views.index, name="index"),
    path("send/", views.send, name="send"),
    path("c/<uuid:pk>/", views.conversation_detail, name="conversation"),
    path("c/<uuid:pk>/delete/", views.delete, name="delete"),
]

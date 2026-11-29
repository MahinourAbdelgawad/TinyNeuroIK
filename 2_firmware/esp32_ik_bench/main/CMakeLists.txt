idf_component_register(SRCS "main.cc" "arm.c"
                       INCLUDE_DIRS "." "models"
                       PRIV_REQUIRES esp_timer)

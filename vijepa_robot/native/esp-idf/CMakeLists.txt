# Add this folder as an ESP-IDF extra component. No GPIO or actuator driver.
idf_component_register(SRCS "../core.c" INCLUDE_DIRS "..")

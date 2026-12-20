# Resolve CBLAS on the consumer's machine as well as for the source build.
# The installed static target must not embed the build host's SDK paths.
if(NOT TARGET PerDif::CBLAS)
  add_library(PerDif::CBLAS INTERFACE IMPORTED)
  if(APPLE)
    set_property(TARGET PerDif::CBLAS PROPERTY INTERFACE_LINK_LIBRARIES "-framework Accelerate")
    set_property(TARGET PerDif::CBLAS PROPERTY INTERFACE_COMPILE_DEFINITIONS ACCELERATE_NEW_LAPACK)
  else()
    find_path(PERDIF_CBLAS_INCLUDE_DIR NAMES cblas.h PATH_SUFFIXES openblas REQUIRED)
    find_library(PERDIF_CBLAS_LIBRARY NAMES openblas cblas REQUIRED)
    set_target_properties(PerDif::CBLAS PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${PERDIF_CBLAS_INCLUDE_DIR}"
      INTERFACE_LINK_LIBRARIES "${PERDIF_CBLAS_LIBRARY}")
  endif()
endif()

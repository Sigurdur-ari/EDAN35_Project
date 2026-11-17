FetchContent_Declare (
	resources
	URL [[http://fileadmin.cs.lth.se/cs/Education/EDAF80/assignments/resources.zip]]
	URL_HASH [[SHA512=b25b9342a96339017d1d48aca98b03f3976f11c5d76ed9d40679d57e26fdb4205ff5fed69482b67af649b94dd7b0cf632d1259fffeebf59c03d16d5a6c2cc4f3]]
	SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/res"
	SOURCE_SUBDIR not-a-cmake-project
)

message (STATUS "Fetching resource archive…")
FetchContent_MakeAvailable (resources)

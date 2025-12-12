begin
  require "tensor_ext"
rescue LoadError
  # Fallback for local development where the bundle lives next to the repo root
  require File.expand_path("../tensor_ext", __dir__)
end

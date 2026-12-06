require 'fileutils'
require 'rbconfig'
require 'tmpdir'

mode = ARGV.fetch(0)
abort "Unknown build mode: #{mode}" unless %w[metal portable].include?(mode)
root = File.expand_path('..', __dir__)
inputs = %w[extconf.rb ruby_matrix.c tensor_metal.h tensor_metal.m tensor_ane.h tensor_ane.m include lib test examples]
flags = mode == 'metal' ? %w[--disable-ane] : %w[--disable-metal --disable-ane --disable-openmp --disable-blas]
environment = {'TENSOR_REQUIRE_METAL' => mode == 'metal' ? '1' : nil, 'TENSOR_REQUIRE_ANE' => nil, 'OMP_NUM_THREADS' => '1'}

Dir.mktmpdir('tensor-target-') do |directory|
  inputs.each { |path| FileUtils.cp_r(File.join(root, path), directory) }
  Dir.chdir(directory) do
    puts "Building #{mode} for MRI #{RUBY_VERSION} (#{RUBY_PLATFORM})"
    [[RbConfig.ruby, 'extconf.rb', *flags], ['make', '-j2']].each do |command|
      path = command.include?('extconf.rb') ? 'configure.log' : 'build.log'
      next if system(*command, out: path, err: [:child, :out])

      warn File.read(path)
      abort "Failed: #{command.join(' ')}"
    end
    expected = mode == 'metal' ? 'Tensor.devices.include?(:metal)' : 'Tensor.devices == [:cpu] && Tensor.cpu_backend == :portable'
    abort 'Unexpected backend inventory' unless system(RbConfig.ruby, '-I.', '-Ilib', '-rtensor', '-e', "abort unless #{expected}; p Tensor.devices")
    suites = Dir['test/test*.rb'].sort
    suites.each do |path|
      output = IO.popen(environment, [RbConfig.ruby, '-I.', path], err: [:child, :out], &:read)
      abort "#{path}:\n#{output}" unless $?.success?
      puts "#{path}: #{output.lines.last&.strip}"
    end
    puts "Passed #{suites.size} suites (#{mode}, #{RUBY_PLATFORM})"
  end
end

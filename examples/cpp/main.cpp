// R8 Morse AI v1.0. Short 8 kHz mono float32 clip, full graph + greedy CTC.
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Complex = std::complex<double>;

// model/frontend.json: one independent biquad per (band, offset).
constexpr double offsets[] = {-96,-48,-24,-12,-6,0,6,12,24,48,96};
constexpr double sos[3][6] = {
    {3.4410777561222594e-05, 6.882155512244519e-05, 3.4410777561222594e-05, 1.0, -1.9833395695993392, 0.9834772127095841},
    {0.0001365107220938609, 0.0002730214441877218, 0.0001365107220938609, 1.0, -1.9666813852634852, 0.9672274281518607},
    {0.0005371697748120568, 0.0010743395496241137, 0.0005371697748120568, 1.0, -1.9333802258799302, 0.9355289049791784}
};
constexpr const char* vocab[] = {"<BLANK>", " ", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ".", ",", "?", "'", "/", ")", ":", "-", "\"", "@", "!", "<AA>", "<AR>", "<AS>", "<BT>", "<HH>", "<KN>", "<SK>", "<SN>", "<SOS>"};

std::vector<float> features(const std::vector<float>& pcm, double af) {
    std::array<Complex,33> s1{}, s2{}, prev{}, v{};
    std::vector<float> out;
    double floor = 0.03;
    const auto count = (pcm.size() + 79) / 80 * 80;
    for (size_t n = 0; n < count; ++n) {
        double x = n < pcm.size() ? pcm[n] : 0.;
        if (!std::isfinite(x)) throw std::invalid_argument("Non-finite PCM");
        for (int j = 0; j < 11; ++j) {
            Complex z = x * std::polar(1., -6.283185307179586 * (n/8000.) * (af + offsets[j]));
            for (int b = 0; b < 3; ++b) {
                int i = b*11+j;
                const auto& c = sos[b];
                v[i] = c[0]*z + s1[i];
                s1[i] = c[1]*z - c[4]*v[i] + s2[i];
                s2[i] = c[2]*z - c[5]*v[i];
            }
        }
        if (n % 80 != 79) continue;
        std::array<double,4> outer{abs(v[22]),abs(v[23]),abs(v[31]),abs(v[32])};
        std::sort(outer.begin(), outer.end());
        floor = .98*floor + .02*std::max(.003, (outer[1]+outer[2])*.5);
        for (int i = 0; i < 33; ++i) {
            double amp = abs(v[i]);
            Complex cross = v[i]*conj(prev[i]);
            Complex phase = cross/(abs(cross)+1e-6) * (amp/(amp+floor));
            out.push_back(float(std::log1p(amp/floor)));
            out.push_back(float(phase.real()));
            out.push_back(float(phase.imag()));
        }
        prev = v;
    }
    return out;
}

std::vector<char> readFile(const char* path, std::streamoff limit) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    auto n = in.tellg();
    if (n <= 0 || n > limit) throw std::runtime_error(std::string("Invalid file or size: ")+path);
    std::vector<char> bytes(static_cast<size_t>(n));
    in.seekg(0);
    if (!in.read(bytes.data(), n)) throw std::runtime_error("Incomplete read");
    return bytes;
}

int main(int argc, char** argv) try {
    if (argc != 4) throw std::invalid_argument("Usage: r8 MODEL.onnx CLIP.f32 AF_HZ");
    double af = std::stod(argv[3]);
    if (!(af > 250 && af < 3000)) throw std::invalid_argument("Invalid audio pitch");
    auto bytes = readFile(argv[2], 80000 * 4);
    if (bytes.size() % 4) throw std::invalid_argument("Expected float32 samples");
    std::vector<float> pcm(bytes.size()/4);
    std::memcpy(pcm.data(), bytes.data(), bytes.size());
    auto data = features(pcm, af);
    auto model = readFile(argv[1], 8000000);
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "r8");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    Ort::Session session(env, model.data(), model.size(), options);
    Ort::MemoryInfo cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    int64_t shape[] = {1, static_cast<int64_t>(data.size()/99), 99};
    auto tensor = Ort::Value::CreateTensor<float>(cpu, data.data(), data.size(), shape, 3);
    const char* inputs[] = {"features"};
    const char* outputs[] = {"logits"};
    auto result = session.Run(Ort::RunOptions{nullptr}, inputs, &tensor, 1, outputs, 1);
    if (result[0].GetTensorTypeAndShapeInfo().GetShape() != std::vector<int64_t>{1,shape[1],58})
        throw std::runtime_error("Unexpected output shape");
    const auto* p = result[0].GetTensorData<float>();
    int previous = 0;
    for (int64_t t = 0; t < shape[1]; ++t, p += 58) {
        int id = 0;
        float best = p[0] - 1.f;
        for (int i = 1; i < 58; ++i) {
            if (p[i] > best) { id = i; best = p[i]; }
        }
        if (id && id != previous) std::cout << vocab[id];
        previous = id;
    }
    std::cout << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
